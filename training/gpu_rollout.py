"""GPU-resident trajectory collection and actor-critic loss."""

from dataclasses import dataclass

import torch

from gpu_observation import ObservationLimits
from gpu_policy_selection import policy_inputs
from gpu_round_rules import round_winners


POLICY_STATE_FIELDS = (
    "animal_mask", "hand_mask", "hand_traits", "round", "feeding_turn",
    "trait_last_turn", "trait_last_round", "food", "light_food", "sleeping",
    "poisoned", "predator_used", "trait_ids", "fat_stored", "pair_first",
    "pair_second", "pair_mask", "pair_trait", "scores", "discard_mask",
    "passed", "food_supply", "final_round", "action_done", "active_player",
    "first_player", "phase", "defense_target", "defense_attacker",
    "defense_fast_used", "defense_redirected",
)
_TRAIT_STATE_FIELDS = ("trait_ids", "trait_last_turn", "trait_last_round", "fat_stored")


@dataclass(frozen=True)
class Decision:
    state: dict
    phase: str
    mask: torch.Tensor
    choice: torch.Tensor
    returns: torch.Tensor
    limits: ObservationLimits | None = None
    defense_trait_capacity: int | None = None


def decision_loss(model, decision, check_legal=True):
    """Recompute one step's unnormalized actor-critic loss without updating weights."""
    observation, candidates, *_ = policy_inputs(
        decision.state, decision.phase, decision.limits, decision.defense_trait_capacity)
    logits, mask, encoded = model._encode(observation + candidates)
    ids = torch.arange(logits.shape[1], dtype=decision.choice.dtype, device=logits.device)
    chosen = ids.unsqueeze(0) == decision.choice.unsqueeze(-1)
    invalid = decision.mask & ~(chosen & mask).any(dim=-1)
    if check_legal and invalid.any().item():
        raise ValueError("recorded decision is not a legal policy action")
    empty = ~mask.any(dim=-1)
    dummy = empty.unsqueeze(-1) & (ids == 0).unsqueeze(0)
    safe_mask = mask | dummy
    logits = torch.where(dummy, torch.zeros_like(logits), logits)
    log_probs = torch.log_softmax(logits.masked_fill(~safe_mask, -torch.inf), dim=-1)
    safe_log_probs = log_probs.masked_fill(~safe_mask, 0)
    selected = (safe_log_probs * chosen.to(logits.dtype)).sum(dim=-1)
    entropy = -(log_probs.exp() * safe_log_probs).sum(dim=-1)
    value = model.value_head(encoded).squeeze(-1)
    advantage = decision.returns - value.detach()
    loss = -selected * advantage - 0.01 * entropy + 0.5 * (value - decision.returns).square()
    if not check_legal:
        loss = torch.where(invalid, torch.full_like(loss, float("nan")), loss)
    return torch.where(decision.mask, loss, torch.zeros_like(loss)).sum()


class GpuRollout:
    """Keep immutable state snapshots and per-game round feedback on the device."""

    def __init__(self, learner):
        if isinstance(learner, torch.Tensor):
            if learner.ndim != 1 or learner.dtype not in (torch.int32, torch.int64):
                raise ValueError("learner seats must be a one-dimensional integer tensor")
        elif not isinstance(learner, int) or isinstance(learner, bool) or learner < 0:
            raise ValueError("learner must be a nonnegative player seat")
        self.learner = learner
        self.events = []
        self.layout = None

    def _check(self, state, enabled):
        layout = (state["passed"].shape, state["passed"].device)
        if isinstance(self.learner, torch.Tensor):
            if (self.learner.shape != layout[0][:1] or self.learner.device != layout[1]):
                raise ValueError("learner seats must match the game batch and device")
        elif self.learner >= layout[0][1]:
            raise ValueError("learner seat is outside the game")
        if self.layout is not None and self.layout != layout:
            raise ValueError("all trajectory events must use the same batch and device")
        if enabled.shape != layout[0][:1] or enabled.dtype != torch.bool or enabled.device != layout[1]:
            raise ValueError("enabled must be a boolean for each game on the same device")
        self.layout = layout

    def decision(self, state, phase, enabled, choice, limits=None, trait_extent=None):
        self._check(state, enabled)
        if phase not in ("development", "feeding", "defense"):
            raise ValueError("unknown decision phase")
        if (choice.shape != enabled.shape or choice.device != enabled.device or
                choice.dtype not in (torch.int32, torch.int64)):
            raise ValueError("choice must contain one index per game on the same device")
        if phase == "defense":
            capacity = state["animal_mask"].shape[-1]
            viewer = torch.floor(state["defense_target"] / capacity)
        else:
            viewer = state["active_player"]
        rows = (enabled & (viewer == self.learner)).nonzero(as_tuple=True)[0]
        if not rows.numel():
            return
        compact_rows = rows.numel() < enabled.numel()
        capacity = state["trait_ids"].shape[-1]
        width = capacity
        defense_trait_capacity = None
        if trait_extent is not None:
            width = min(capacity, 1 << (max(1, trait_extent) - 1).bit_length())
            if width < capacity and phase == "defense":
                defense_trait_capacity = capacity
        policy_state = {}
        for name in POLICY_STATE_FIELDS:
            value = state[name]
            sliced = width < capacity and name in _TRAIT_STATE_FIELDS
            if sliced:
                value = value[..., :width]
            if compact_rows:
                value = value.index_select(0, rows)
            elif sliced:
                # Do not keep the backing storage of the full trait tensor.
                value = value.clone()
            policy_state[name] = value
        self.events.append(("decision", policy_state, phase, rows, choice.index_select(0, rows),
                            limits, defense_trait_capacity))

    def round(self, state, enabled):
        self._check(state, enabled)
        scores = state["scores"]
        self.events.append(("round", enabled, scores, round_winners(scores, state["discard_mask"])))

    def returns(self, winners, round_weight=0.0, round_win_weight=0.0):
        if (winners.ndim != 2 or winners.dtype != torch.bool or winners.shape[1] < 2 or
                (not isinstance(self.learner, torch.Tensor) and self.learner >= winners.shape[1])):
            raise ValueError("winners must contain all player seats")
        if self.layout is not None and (winners.shape, winners.device) != self.layout:
            raise ValueError("winners must match the trajectory batch and device")
        learner = self.learner
        if isinstance(learner, torch.Tensor):
            if (learner.shape != winners.shape[:1] or learner.device != winners.device or
                    ((learner < 0) | (learner >= winners.shape[1])).any().item()):
                raise ValueError("learner seats must match winners and contain valid player seats")
            learner = learner.to(torch.long).unsqueeze(-1)
        if (~winners.any(dim=-1)).any().item():
            raise ValueError("each game must have at least one winner")
        players = winners.shape[1]
        all_won = winners.all(dim=-1)
        learner_won = (winners.gather(1, learner).squeeze(-1) if isinstance(learner, torch.Tensor)
                       else winners[:, learner])
        terminal = torch.where(all_won, torch.zeros_like(winners[:, 0], dtype=torch.float32),
                               torch.where(learner_won, 1., -1.))
        total_rounds = torch.zeros_like(terminal)
        for event in self.events:
            if event[0] == "round":
                total_rounds = total_rounds + event[1].to(terminal.dtype)
        if (round_weight > 0 or round_win_weight > 0) and (total_rounds == 0).any().item():
            raise ValueError("round feedback is missing for at least one game")
        future_scores = torch.zeros_like(terminal)
        future_wins = torch.zeros_like(terminal)
        decisions = []
        for event in reversed(self.events):
            if event[0] == "round":
                _, enabled, scores, round_winners = event
                score = (scores.gather(1, learner).squeeze(-1)
                         if isinstance(learner, torch.Tensor) else scores[:, learner])
                total = scores.sum(dim=-1)
                relative = (score - (total - score) / (players - 1)) / total.clamp_min(1)
                future_scores = future_scores + torch.where(enabled, relative, 0.)
                round_won = (round_winners.gather(1, learner).squeeze(-1)
                             if isinstance(learner, torch.Tensor)
                             else round_winners[:, learner])
                won = round_won & ~round_winners.all(dim=-1)
                future_wins = future_wins + (enabled & won).to(terminal.dtype)
            else:
                _, state, phase, rows, choice, limits, defense_trait_capacity = event
                feedback = (round_weight * future_scores + round_win_weight * future_wins)
                feedback = feedback / total_rounds.clamp_min(1)
                mask = torch.ones_like(rows, dtype=torch.bool)
                decisions.append(Decision(state, phase, mask, choice,
                                          (terminal + feedback).index_select(0, rows),
                                          limits, defense_trait_capacity))
        decisions.reverse()
        return decisions
