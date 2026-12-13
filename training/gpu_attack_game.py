"""Attack and automatic defense continuation for batched games."""

import torch

from gpu_attack_step import start_attack
from gpu_defense_rules import defense_actions
from gpu_defense_step import fast_defense, mimic_defense
from gpu_finish_attack import finish_eaten, finish_tail
from gpu_food_step import animal_need


def continue_attack(state, enabled, pair_limit=None):
    """Resolve unprotected targets or expose a pending defense decision."""
    mask = state["animal_mask"]
    batch, players, capacity = mask.shape
    total = players * capacity
    dtype, device = state["food"].dtype, mask.device
    ids = torch.arange(total, dtype=dtype, device=device)
    owners = torch.arange(players, dtype=dtype, device=device).view(1, players, 1)
    owners = owners.expand(batch, -1, capacity).reshape(batch, total)
    flat_mask = mask.reshape(batch, total)
    traits = state["trait_ids"].reshape(batch, total, -1)
    last_round = state["trait_last_round"].reshape(batch, total, -1)
    food = state["food"].reshape(batch, total)
    sleeping = state["sleeping"].reshape(batch, total)
    attacker, target = state["defense_attacker"], state["defense_target"]
    attacker_present = ((ids == attacker.unsqueeze(-1)) & flat_mask).any(dim=-1)
    target_selected = (ids == target.unsqueeze(-1)) & flat_mask
    target_present = target_selected.any(dim=-1)
    valid = (enabled & (state["stage"] == 4) & ~state["game_finished"] & ~state["error"] &
             attacker_present & target_present & (attacker != target))
    invalid = enabled & ~valid
    mimic_used = ((traits == 6) & (last_round == state["round"][:, None, None]) &
                  target_selected.unsqueeze(-1)).flatten(1).any(dim=-1)
    fast, mimic, tail_traits, tail_pairs, _ = defense_actions(
        traits, owners, flat_mask, sleeping | (food >= animal_need(traits)),
        state["pair_first"], state["pair_second"], state["pair_trait"], state["pair_mask"],
        attacker, target, state["defense_fast_used"], state["defense_redirected"], mimic_used)
    protected = fast | mimic.any(dim=-1) | tail_traits.any(dim=-1) | tail_pairs.any(dim=-1)
    automatic = valid & ~protected
    result, eaten, error = finish_eaten(state, automatic, pair_limit)
    waiting = valid & protected
    result["phase"] = torch.where(waiting, torch.full_like(state["phase"], 2),
                                  torch.where(eaten, torch.ones_like(state["phase"]), state["phase"]))
    result["stage"] = torch.where(eaten, torch.ones_like(state["stage"]), state["stage"])
    result["error"] = state["error"] | invalid | error
    return result, waiting, eaten, invalid | error


def attack_step(state, attacker, target, legal, enabled, pair_limit=None):
    """Start an attack and continue it until a defense decision or resolution."""
    mask = state["animal_mask"]
    batch, players, capacity = mask.shape
    total = players * capacity
    dtype, device = state["food"].dtype, mask.device
    owners = torch.arange(players, dtype=dtype, device=device).view(1, players, 1)
    owners = owners.expand(batch, -1, capacity).reshape(batch, total)
    valid = (enabled & legal & (state["stage"] == 1) & ~state["game_finished"] &
             ~state["error"] & ~state["action_done"] & (state["defense_attacker"] < 0))
    started = start_attack(
        state["predator_used"].reshape(batch, total), mask.reshape(batch, total),
        state["trait_ids"].reshape(batch, total, -1), owners, state["active_player"],
        attacker, target, state["defense_attacker"], state["defense_target"],
        state["defense_original_target"], state["defense_fast_used"],
        state["defense_original_fast_used"], state["defense_redirected"], valid)
    names = ("predator_used", "defense_attacker", "defense_target", "defense_original_target",
             "defense_fast_used", "defense_original_fast_used", "defense_redirected")
    success = started[-1]
    pending = dict(state)
    for name, value in zip(names, started[:-1]):
        pending[name] = value.reshape_as(state[name])
    pending["stage"] = torch.where(success, torch.full_like(state["stage"], 4), state["stage"])
    result, waiting, eaten, continuation_error = continue_attack(pending, success, pair_limit)
    error = (enabled & ~success) | continuation_error
    result = {
        name: torch.where(error.view(-1, *([1] * (value.ndim - 1))), state[name], value)
        for name, value in result.items()
    }
    result["error"] = state["error"] | error
    return result, waiting, eaten, error


def defense_step(state, kind, choice_kind, choice_index, roll, legal, enabled,
                 branch_flags=None, pair_limit=None):
    """Apply one validated defense action and continue an unresolved attack."""
    mask = state["animal_mask"]
    batch, players, capacity = mask.shape
    total = players * capacity
    traits = state["trait_ids"].reshape(batch, total, -1)
    last_round = state["trait_last_round"].reshape(batch, total, -1)
    valid = (enabled & legal & (state["stage"] == 4) & (state["phase"] == 2) &
             ~state["game_finished"] & ~state["error"])
    fast = valid & (kind == 10)
    mimic = valid & (kind == 11)
    tail = valid & (kind == 12)
    accept = valid & (kind == 13)
    if branch_flags is None:
        has_fast, has_mimic, has_tail, has_accept = torch.stack(
            (fast, mimic, tail, accept)).any(dim=1).cpu().tolist()
    else:
        has_fast, has_mimic, has_tail, has_accept = branch_flags
    empty = torch.zeros_like(valid)

    if has_fast:
        fast_result = fast_defense(
            state["defense_attacker"], state["defense_target"], state["defense_original_target"],
            state["defense_fast_used"], state["defense_original_fast_used"],
            state["defense_redirected"], state["action_done"], state["turn_changed"], roll, fast)
        (fast_attacker, fast_target, fast_used, fast_original_used, fast_done,
         fast_changed, escaped, fast_continue, fast_error) = fast_result
    else:
        escaped = fast_continue = fast_error = empty
    if has_mimic:
        mimic_result = mimic_defense(
            traits, last_round, mask.reshape(batch, total), state["defense_target"],
            choice_index, state["defense_fast_used"], state["defense_redirected"],
            state["round"], mimic)
        mimic_last, mimic_target, mimic_fast, mimic_redirected, mimic_success = mimic_result
    else:
        mimic_success = empty
    if has_tail:
        tail_result, tail_success, tail_error = finish_tail(
            state, choice_kind, choice_index, tail, pair_limit)
    else:
        tail_success = tail_error = empty
    if has_accept:
        eaten_result, eaten_success, eaten_error = finish_eaten(state, accept, pair_limit)
    else:
        eaten_success = eaten_error = empty
    continuation = dict(state)

    def select(name, candidates):
        value = state[name]
        for present, rows, candidate in candidates:
            if not present:
                continue
            row_mask = rows.view(-1, *([1] * (value.ndim - 1)))
            value = torch.where(row_mask, candidate.reshape_as(value), value)
        continuation[name] = value

    if has_fast or has_mimic:
        select("defense_attacker", ((has_fast, fast, fast_attacker if has_fast else None),))
        select("defense_target", ((has_fast, fast, fast_target if has_fast else None),
                                  (has_mimic, mimic_success, mimic_target if has_mimic else None)))
        select("defense_fast_used", ((has_fast, fast, fast_used if has_fast else None),
                                     (has_mimic, mimic_success, mimic_fast if has_mimic else None)))
        select("defense_original_fast_used",
               ((has_fast, fast, fast_original_used if has_fast else None),))
        select("defense_redirected",
               ((has_mimic, mimic_success, mimic_redirected if has_mimic else None),))
        select("trait_last_round", ((has_mimic, mimic_success, mimic_last if has_mimic else None),))
        select("action_done", ((has_fast, fast, fast_done if has_fast else None),))
        select("turn_changed", ((has_fast, fast, fast_changed if has_fast else None),))
    for name in state:
        if name in ("error", "stage", "phase"):
            continue
        select_rows = lambda rows: rows.view(-1, *([1] * (state[name].ndim - 1)))
        if has_tail:
            continuation[name] = torch.where(select_rows(tail_success), tail_result[name],
                                             continuation[name])
        if has_accept:
            continuation[name] = torch.where(select_rows(eaten_success), eaten_result[name],
                                             continuation[name])
    direct_finished = escaped | tail_success | eaten_success
    continuation["stage"] = torch.where(direct_finished, torch.ones_like(state["stage"]), state["stage"])
    continuation["phase"] = torch.where(direct_finished, torch.ones_like(state["phase"]), state["phase"])
    more = fast_continue | mimic_success
    if has_fast or has_mimic:
        result, waiting, auto_eaten, continuation_error = continue_attack(
            continuation, more, pair_limit)
    else:
        result, waiting, auto_eaten, continuation_error = continuation, empty, empty, empty
    error = (enabled & ~(escaped | fast_continue | mimic_success | tail_success | eaten_success) |
             fast_error | tail_error | eaten_error | continuation_error)
    result = {
        name: torch.where(error.view(-1, *([1] * (value.ndim - 1))), state[name], value)
        for name, value in result.items()
    }
    result["error"] = state["error"] | error
    return result, waiting, direct_finished | auto_eaten, error
