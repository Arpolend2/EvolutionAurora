"""Connect GPU policy decisions to experimental game transitions."""

import torch

from gpu_attack_game import attack_step, defense_step
from gpu_feeding_game import feeding_step
from gpu_feeding_turns import pass_feeding
from gpu_game import development_step
from gpu_policy_selection import choose_action


def decision_step(state, model, phase, enabled, dice, roll, sample=False, limits=None,
                  pair_limit=None):
    """Choose and apply one phase-specific decision for selected batch rows."""
    action, available, logits, index = choose_action(
        state, model, phase, sample=sample, limits=limits, enabled=enabled)
    selected = enabled & available
    missing = enabled & ~available
    kind = action["kind"]
    if phase == "development":
        result, success, error = development_step(
            state, kind, action["card"], action["first"], action["second"],
            action["property"], available, selected, dice)
    elif phase == "feeding":
        normal = selected & ((kind == 4) | (kind == 6) | (kind == 7) | (kind == 8))
        attacking = selected & (kind == 5)
        passing = selected & (kind == 9)
        branch_flags = torch.stack((
            selected & (kind == 4),
            selected & (kind == 6) & ((action["trait"] == 12) | (action["trait"] == 13)),
            selected & (kind == 7),
            selected & (kind == 8),
            attacking,
            passing)).any(dim=1).cpu().tolist()
        has_normal, has_attack, has_pass = any(branch_flags[:4]), branch_flags[4], branch_flags[5]
        result = dict(state)
        empty = torch.zeros_like(selected)
        normal_success = normal_error = waiting = eaten = attack_error = pass_success = \
            pass_error = empty
        if has_normal:
            result, normal_success, normal_error = feeding_step(
                result, kind, action["first"], action["second"], action["trait"],
                action["amount"], action["light"], available, normal, branch_flags[:4], pair_limit)
        if has_attack:
            result, waiting, eaten, attack_error = attack_step(
                result, action["first"], action["second"], available, attacking, pair_limit)
        if has_pass:
            result, pass_success, pass_error = pass_feeding(result, available, passing)
        success = normal_success | waiting | eaten | pass_success
        error = normal_error | attack_error | pass_error | (selected & ~(normal | attacking | passing))
    elif phase == "defense":
        branch_flags = torch.stack(tuple(selected & (kind == defense_kind)
                                         for defense_kind in (10, 11, 12, 13))).any(
                                             dim=1).cpu().tolist()
        result, waiting, finished, error = defense_step(
            state, kind, action["choice_kind"], action["choice_index"],
            roll, available, selected, branch_flags, pair_limit)
        success = waiting | finished
    else:
        raise ValueError("unknown decision phase")
    result["error"] = result["error"] | missing | error
    return result, action, success, missing | error, logits, index
