"""Defense state transitions for the experimental batched simulator."""

import torch


def fast_defense(attacker, target, original_target, fast_used, original_fast_used,
                 redirected, action_done, turn_changed, roll, allowed):
    """Resolve the speed roll; the caller continues the attack when indicated."""
    valid_roll = (roll >= 1) & (roll <= 6) & (roll == torch.floor(roll))
    error = allowed & ~valid_roll
    active = allowed & valid_roll
    evaded = active & (roll >= 4)
    escaped = evaded & ~redirected
    restore_target = evaded & redirected
    next_attacker = torch.where(escaped, torch.full_like(attacker, -1), attacker)
    next_target = torch.where(escaped, torch.full_like(target, -1),
                              torch.where(restore_target, original_target, target))
    next_fast = torch.where(restore_target, original_fast_used, fast_used | active)
    next_original_fast = original_fast_used | (active & ~redirected)
    return (next_attacker, next_target, next_fast, next_original_fast,
            action_done | escaped, turn_changed | escaped, escaped, active & ~escaped, error)


def mimic_defense(traits, trait_last_round, animal_mask, target, choice, fast_used,
                  redirected, round_number, legal):
    """Redirect a validated mimicry action; caller continues the attack."""
    dtype, device = traits.dtype, traits.device
    ids = torch.arange(traits.shape[1], dtype=dtype, device=device)
    target_mask = (ids == target.to(dtype).unsqueeze(-1)) & animal_mask
    choice_mask = (ids == choice.to(dtype).unsqueeze(-1)) & animal_mask
    mimic = (traits == 6) & target_mask.unsqueeze(-1)
    success = legal & mimic.any(dim=(1, 2)) & choice_mask.any(dim=-1) & ~redirected
    trait_last_round = torch.where(mimic & success[:, None, None],
                                   round_number[:, None, None], trait_last_round)
    return (trait_last_round, torch.where(success, choice, target),
            torch.where(success, torch.zeros_like(fast_used), fast_used),
            redirected | success, success)
