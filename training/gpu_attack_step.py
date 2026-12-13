"""Attack initiation for the experimental batched simulator."""

import torch


def start_attack(predator_used, animal_mask, traits, owners, active_player,
                 attacker, target, defense_attacker, defense_target,
                 original_target, fast_used, original_fast_used, redirected, legal):
    """Begin a validated attack; caller then checks and resolves defense."""
    dtype, device = traits.dtype, traits.device
    ids = torch.arange(traits.shape[1], dtype=dtype, device=device)
    attacker_mask = ((ids == attacker.to(dtype).unsqueeze(-1)) & animal_mask &
                     (owners == active_player.to(owners.dtype).unsqueeze(-1)))
    target_mask = (ids == target.to(dtype).unsqueeze(-1)) & animal_mask
    predator = (traits == 18).any(dim=-1)
    valid_attacker = (attacker_mask & predator & ~predator_used).any(dim=-1)
    success = legal & valid_attacker & target_mask.any(dim=-1) & (attacker != target)
    predator_used = predator_used | (attacker_mask & success.unsqueeze(-1))
    return (predator_used, torch.where(success, attacker, defense_attacker),
            torch.where(success, target, defense_target),
            torch.where(success, target, original_target),
            torch.where(success, torch.zeros_like(fast_used), fast_used),
            torch.where(success, torch.zeros_like(original_fast_used), original_fast_used),
            torch.where(success, torch.zeros_like(redirected), redirected), success)
