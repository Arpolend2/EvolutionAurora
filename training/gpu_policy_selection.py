"""Choose policy actions on the same device as experimental batched games."""

import torch

from gpu_observation import build_observation, to_board_index, to_observation_index
from gpu_policy_actions import (defense_policy_actions, development_policy_actions,
                                feeding_policy_actions)


class PerGamePolicies:
    """Select the learner or opponent independently for each game row."""

    def __init__(self, learner, opponent, learner_seat):
        if not isinstance(learner_seat, torch.Tensor) or learner_seat.ndim != 1:
            raise ValueError("learner seats must be a one-dimensional tensor")
        self.learner = learner
        self.opponent = opponent
        self.learner_seat = learner_seat


def _choose(model, observation, candidates, trait_slots, board_map, capacity, viewer, sample,
            enabled):
    def score(policy, policy_observation, policy_candidates, policy_trait_slots,
              policy_board_map):
        if hasattr(policy, "score_gpu"):
            return policy.score_gpu(policy_observation, policy_candidates, policy_trait_slots,
                                    policy_board_map, capacity)
        return policy._encode(policy_observation + policy_candidates)[0]

    if isinstance(model, PerGamePolicies):
        if (model.learner_seat.shape != viewer.shape or
                model.learner_seat.device != viewer.device):
            raise ValueError("learner seats must match the game batch and device")
        policies = (model.learner, model.opponent)
        row_masks = (viewer == model.learner_seat, viewer != model.learner_seat)
    elif isinstance(model, (tuple, list)):
        if len(model) != observation[2].shape[1]:
            raise ValueError("one policy per player is required")
        policies = model
        row_masks = tuple(viewer == seat for seat in range(len(model)))
    else:
        policies = ()
        row_masks = ()

    if policies:
        logits = None
        batch_rows = torch.arange(viewer.shape[0], device=viewer.device).unsqueeze(-1)
        for policy, row_mask in zip(policies, row_masks):
            if enabled is not None:
                row_mask = row_mask & enabled
            rows = row_mask.nonzero(as_tuple=True)[0]
            if not rows.numel():
                continue
            selected_observation = tuple(value.index_select(0, rows) for value in observation)
            selected_candidates = tuple(value.index_select(0, rows) for value in candidates)
            selected_trait_slots = trait_slots.index_select(0, rows)
            selected_board_map = board_map.index_select(0, rows)
            selected_logits = score(policy, selected_observation, selected_candidates,
                                    selected_trait_slots, selected_board_map)
            placement = (batch_rows == rows.unsqueeze(0)).to(selected_logits.dtype)
            selected_logits = torch.where(
                selected_candidates[-1], selected_logits, torch.zeros_like(selected_logits))
            contribution = torch.bmm(placement.unsqueeze(0),
                                     selected_logits.unsqueeze(0)).squeeze(0)
            if logits is None:
                logits = torch.zeros_like(candidates[-1], dtype=selected_logits.dtype)
            logits = logits + contribution
        if logits is None:
            if enabled is None:
                raise ValueError("no policy is assigned to any game row")
            logits = torch.zeros_like(candidates[-1], dtype=observation[0].dtype)
        logits = logits.masked_fill(~candidates[-1], -torch.inf)
    else:
        logits = score(model, observation, candidates, trait_slots, board_map)
    mask = candidates[-1]
    if isinstance(sample, (tuple, list)):
        if len(sample) != observation[2].shape[1] or any(type(value) is not bool for value in sample):
            raise ValueError("sampling configuration must contain one boolean per player")
        sample_rows = torch.zeros_like(viewer, dtype=torch.bool)
        for seat, enabled in enumerate(sample):
            if enabled:
                sample_rows = sample_rows | (viewer == seat)
    elif isinstance(sample, torch.Tensor):
        if sample.dtype != torch.bool or sample.shape != viewer.shape or sample.device != viewer.device:
            raise ValueError("sampling mask must match the game batch and device")
        sample_rows = sample
    elif isinstance(sample, bool):
        if sample and isinstance(model, PerGamePolicies):
            sample_rows = viewer == model.learner_seat
        else:
            sample_rows = torch.full_like(viewer, sample, dtype=torch.bool)
    else:
        raise ValueError("sampling configuration must be a boolean or one boolean per player")
    if sample is True or (isinstance(sample, (tuple, list)) and any(sample)):
        noise = torch.rand(logits.shape, dtype=logits.dtype, device=logits.device)
        noise = -torch.log(-torch.log(noise.clamp(1e-6, 1 - 1e-6)))
        scores = torch.where(sample_rows.unsqueeze(-1), logits + noise, logits)
    else:
        scores = logits
    choice = scores.argmax(dim=-1)
    ids = torch.arange(logits.shape[1], dtype=torch.float32, device=logits.device)
    selected = ids == choice.to(torch.float32).unsqueeze(-1)

    def pick(value):
        chosen = selected.view(*selected.shape, *([1] * (value.ndim - 2)))
        return torch.where(chosen, value, torch.zeros_like(value)).sum(dim=1)

    return tuple(pick(value) for value in candidates[:-1]), pick, mask.any(dim=-1), logits, choice


def policy_inputs(state, phase, limits=None, defense_trait_capacity=None):
    """Reconstruct masked policy inputs and selectors for a game state."""
    if phase not in ("development", "feeding", "defense"):
        raise ValueError("unknown decision phase")
    batch, players, capacity = state["animal_mask"].shape
    device = state["animal_mask"].device
    if phase == "defense":
        viewer = torch.floor(state["defense_target"] / capacity)
    else:
        viewer = state["active_player"]
    observation, trait_slots, board_map = build_observation(
        state, viewer, return_board_map=True, limits=limits)
    mask = observation[9]
    selectors = None
    if phase == "development":
        candidates = development_policy_actions(observation)
    elif phase == "feeding":
        candidates = feeding_policy_actions(observation, trait_slots)
    else:
        target = to_observation_index(state["defense_target"], board_map, mask)
        attacker = to_observation_index(state["defense_attacker"], board_map, mask)
        ids = torch.arange(players * capacity, dtype=torch.float32, device=device)
        selected = (ids == state["defense_target"].unsqueeze(-1))
        traits = state["trait_ids"].reshape(batch, players * capacity, -1)
        last = state["trait_last_round"].reshape(batch, players * capacity, -1)
        mimic_used = ((traits == 6) & (last == state["round"][:, None, None]) &
                      selected.unsqueeze(-1)).flatten(1).any(dim=-1)
        if defense_trait_capacity is not None:
            missing = defense_trait_capacity - trait_slots.shape[-1]
            trait_slots = torch.cat((trait_slots, trait_slots.new_zeros(
                (*trait_slots.shape[:-1], missing))), dim=-1)
        candidates, selectors = defense_policy_actions(
            observation, trait_slots, attacker, target, state["defense_fast_used"],
            state["defense_redirected"], mimic_used)
    return observation, candidates, trait_slots, board_map, viewer, selectors


def choose_action(state, model, phase, sample=False, limits=None, enabled=None):
    """Choose one action per row for a common phase; report rows with no actions.

    Returns board indices for animal selectors, and the original logits and
    chosen candidate index for a caller that needs policy-gradient data.
    Sampling can be configured globally or separately for each player seat.
    """
    _, _, capacity = state["animal_mask"].shape
    observation, candidates, trait_slots, board_map, viewer, selectors = policy_inputs(
        state, phase, limits)
    if enabled is not None:
        candidates = (*candidates[:-1], candidates[-1] & enabled.unsqueeze(-1))
    mask = observation[9]
    chosen, pick, valid, logits, index = _choose(
        model, observation, candidates, trait_slots, board_map, capacity, viewer, sample, enabled)
    kind, trait, card, first, second, values = chosen
    action = {
        "kind": kind, "trait": trait, "card": card,
        "first": to_board_index(first, board_map, mask),
        "second": to_board_index(second, board_map, mask),
        "property": values[:, 1], "amount": values[:, 0] * 5,
        "light": values[:, 0] > 0,
    }
    if selectors is not None:
        choice_kind, choice_index = (pick(selector) for selector in selectors)
        board_choice = to_board_index(choice_index, board_map, mask)
        action["choice_kind"] = choice_kind
        action["choice_index"] = torch.where(
            choice_kind == 1, board_choice, choice_index.to(board_choice.dtype))
    return action, valid, logits, index
