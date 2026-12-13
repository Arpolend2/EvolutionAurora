"""Stomp and hibernation actions for the experimental GPU simulator."""

import torch


def activate_trait(sleeping, animal_mask, owners, traits, last_turn, last_round,
                   target, slot, active_player, feeding_turn, round_number,
                   final_round, supply, turn_changed, allowed):
    """Apply one validated-context stomp or hibernation action per batch row."""
    dtype, device = traits.dtype, traits.device
    animal_id = torch.arange(traits.shape[1], dtype=dtype, device=device)
    trait_slot = torch.arange(traits.shape[2], dtype=dtype, device=device)
    selected_animal = ((animal_id == target.to(dtype).unsqueeze(-1)) & animal_mask &
                       (owners == active_player.to(owners.dtype).unsqueeze(-1)))
    selected_trait = selected_animal.unsqueeze(-1) & (trait_slot == slot.to(dtype)[:, None, None])
    stomp = (selected_trait & (traits == 12) & (last_turn != feeding_turn[:, None, None]) &
             (supply > 0)[:, None, None] & allowed[:, None, None])
    sleep = (selected_trait & (traits == 13) & ~sleeping.unsqueeze(-1) &
             (last_round != (round_number - 1)[:, None, None]) &
             ~final_round[:, None, None] & allowed[:, None, None])
    stomp_done = stomp.any(dim=(1, 2))
    sleep_done = sleep.any(dim=(1, 2))
    return (sleeping | sleep.any(dim=-1),
            torch.where(stomp, feeding_turn[:, None, None], last_turn),
            torch.where(sleep, round_number[:, None, None], last_round),
            supply - stomp_done.to(supply.dtype),
            turn_changed | stomp_done | sleep_done, stomp_done | sleep_done)
