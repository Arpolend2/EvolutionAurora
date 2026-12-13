"""Batched defense action masks for the experimental GPU simulator."""

import torch


def defense_actions(traits, owners, animal_mask, fed, pair_first, pair_second,
                    pair_trait, pair_mask, attacker, target, fast_used,
                    redirected, mimic_used):
    """Produce fast, redirect, trait-discard, pair-discard and accept masks."""
    device = traits.device
    dtype = traits.dtype
    count = owners.shape[1]
    ids = torch.arange(count, device=device, dtype=owners.dtype)
    attackers = (attacker.unsqueeze(-1) == ids) & animal_mask
    targets = (target.unsqueeze(-1) == ids) & animal_mask
    trait_present = torch.stack([(traits == item).any(dim=-1) for item in range(20)], dim=-1)
    target_trait = (trait_present & targets.unsqueeze(-1)).any(dim=1)
    attacker_trait = (trait_present & attackers.unsqueeze(-1)).any(dim=1)
    target_owner = (owners * targets.to(owners.dtype)).sum(dim=1)
    pair_target = ((pair_first == target.unsqueeze(-1)) |
                   (pair_second == target.unsqueeze(-1))) & pair_mask
    protected = (((pair_second.unsqueeze(-1) == ids) &
                  (pair_mask & (pair_trait == 8)).unsqueeze(-1)).any(dim=1))
    can_attack = (animal_mask & ~protected &
                  (trait_present[:, :, 1] == attacker_trait[:, 1].unsqueeze(-1)) &
                  (~trait_present[:, :, 2] | attacker_trait[:, 2].unsqueeze(-1)) &
                  (~trait_present[:, :, 16] | attacker_trait[:, 17].unsqueeze(-1)) &
                  (~trait_present[:, :, 15] | ~fed))
    fast = target_trait[:, 5] & ~fast_used
    mimic = (can_attack & (owners == target_owner.unsqueeze(-1)) & ~targets & ~attackers &
             (target_trait[:, 6] & ~redirected & ~mimic_used & ~fast).unsqueeze(-1))
    target_slots = (traits * targets.unsqueeze(-1).to(dtype)).sum(dim=1)
    tail_available = target_trait[:, 10] & ~fast
    tail_traits = (target_slots != 0) & tail_available.unsqueeze(-1)
    tail_pairs = pair_target & tail_available.unsqueeze(-1)
    accept = ~fast & ~mimic.any(dim=-1)
    return fast, mimic, tail_traits, tail_pairs, accept
