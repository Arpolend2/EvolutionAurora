"""Food delivery primitive for the experimental batched simulator."""

import torch


def animal_need(traits):
    dtype = traits.dtype
    return (1 + (traits == 2).any(dim=-1).to(dtype)
            + 2 * (traits == 4).any(dim=-1).to(dtype)
            + (traits == 18).any(dim=-1).to(dtype))


def food_receivers(food, sleeping, animal_mask, traits, fat_stored,
                   pair_first, pair_second, pair_trait, pair_mask):
    indices = torch.arange(food.shape[1], dtype=food.dtype, device=food.device)
    fed = sleeping | (food >= animal_need(traits))
    hungry_first = ((pair_first.unsqueeze(-1) == indices) & animal_mask.unsqueeze(1) &
                    ~fed.unsqueeze(1)).any(dim=-1)
    blocking = pair_mask & (pair_trait == 8) & hungry_first
    blocked = ((pair_second.unsqueeze(-1) == indices) & blocking.unsqueeze(-1)).any(dim=1)
    free_fat = ((traits == 19) & ~fat_stored).any(dim=-1)
    return animal_mask & ~sleeping & ~blocked & (~fed | free_fat)


def give_food(food, light_food, sleeping, animal_mask, traits, fat_stored,
              pair_first, pair_second, pair_trait, pair_mask, target, light):
    """Deliver one token and return updated fields plus an emitted-event mask.

    Animal indices and pair endpoints are flattened board slots. The caller
    owns the food-event queue and must append one event for each successful row.
    """
    animals = food.shape[1]
    device, dtype = food.device, food.dtype
    indices = torch.arange(animals, device=device, dtype=dtype)
    target_mask = (indices.unsqueeze(0) == target.to(dtype).unsqueeze(-1)) & animal_mask
    fed = sleeping | (food >= animal_need(traits))
    free_fat = (traits == 19) & ~fat_stored
    can_receive = food_receivers(food, sleeping, animal_mask, traits, fat_stored,
                                 pair_first, pair_second, pair_trait, pair_mask)
    success = (target_mask & can_receive).any(dim=-1)
    select = target_mask & success.unsqueeze(-1)
    eat = select & ~fed
    store = select & fed
    slots = torch.arange(traits.shape[-1], dtype=dtype, device=device)
    first_free = torch.where(free_fat, slots, torch.full_like(traits, traits.shape[-1])).min(dim=-1).values
    store_slot = store.unsqueeze(-1) & free_fat & (slots == first_free.unsqueeze(-1))
    return (food + eat.to(dtype), light_food + (eat & light.unsqueeze(-1)).to(dtype),
            fat_stored | store_slot, success)


def use_fat(food, sleeping, animal_mask, owners, traits, fat_stored, target,
            active_player, amount, action_done, turn_changed, allowed):
    """Apply fat consumption; caller must resolve any resulting pair effects."""
    dtype, device = food.dtype, food.device
    indices = torch.arange(food.shape[1], dtype=dtype, device=device)
    selected = ((indices == target.to(dtype).unsqueeze(-1)) & animal_mask &
                (owners == active_player.to(owners.dtype).unsqueeze(-1)))
    stored = (traits == 19) & fat_stored
    available = stored.to(dtype).sum(dim=-1)
    need = animal_need(traits)
    count = amount.to(dtype).unsqueeze(-1)
    eligible = (selected & ~sleeping & (count >= 1) & (count <= available) &
                (count <= need - food) & ~action_done.unsqueeze(-1) & allowed.unsqueeze(-1))
    success = eligible.any(dim=-1)
    taken = stored & (stored.to(dtype).cumsum(dim=-1) <= count.unsqueeze(-1))
    taken = taken & eligible.unsqueeze(-1)
    return (food + eligible.to(dtype) * count, fat_stored & ~taken,
            action_done | success, turn_changed | success, success)


def feed_from_supply(food, light_food, sleeping, animal_mask, owners, traits,
                     fat_stored, pair_first, pair_second, pair_trait, pair_mask,
                     target, active_player, supply, action_done, turn_changed, allowed):
    """Apply a supply feeding action up to, but not including, pair effects."""
    dtype, device = food.dtype, food.device
    indices = torch.arange(food.shape[1], dtype=dtype, device=device)
    selected = ((indices == target.to(dtype).unsqueeze(-1)) & animal_mask &
                (owners == active_player.to(owners.dtype).unsqueeze(-1))).any(dim=-1)
    permitted = allowed & ~action_done & (supply > 0) & selected
    gated_target = torch.where(permitted, target.to(dtype), torch.full_like(target, -1, dtype=dtype))
    new_food, new_light, new_fat, success = give_food(
        food, light_food, sleeping, animal_mask, traits, fat_stored,
        pair_first, pair_second, pair_trait, pair_mask, gated_target,
        torch.ones_like(permitted))
    return (new_food, new_light, new_fat, supply - success.to(supply.dtype),
            action_done | success, turn_changed | success, success)


def steal_food(food, light_food, sleeping, animal_mask, owners, traits, fat_stored,
               last_round, pair_first, pair_second, pair_trait, pair_mask,
               pirate, target, active_player, round_number, light, turn_changed, allowed):
    """Apply piracy before resolving the food event and its pair effects."""
    dtype, device = food.dtype, food.device
    indices = torch.arange(food.shape[1], dtype=dtype, device=device)
    slots = torch.arange(traits.shape[-1], dtype=dtype, device=device)
    pirate_mask = ((indices == pirate.to(dtype).unsqueeze(-1)) & animal_mask &
                   (owners == active_player.to(owners.dtype).unsqueeze(-1)))
    target_mask = (indices == target.to(dtype).unsqueeze(-1)) & animal_mask
    pirate_slots = pirate_mask.unsqueeze(-1) & (traits == 9)
    first_slot = torch.where(pirate_slots, slots, torch.full_like(traits, traits.shape[-1]))
    first_slot = first_slot.min(dim=-1).values
    pirate_trait = pirate_slots & (slots == first_slot.unsqueeze(-1))
    available_trait = (pirate_trait & (last_round != round_number[:, None, None])).any(dim=(1, 2))
    receivers = food_receivers(food, sleeping, animal_mask, traits, fat_stored,
                               pair_first, pair_second, pair_trait, pair_mask)
    can_receive = (receivers & pirate_mask).any(dim=-1)
    target_fed = sleeping | (food >= animal_need(traits))
    tokens = torch.where(light.unsqueeze(-1), light_food, food - light_food)
    target_valid = (target_mask & ~target_fed & (tokens > 0)).any(dim=-1)
    success = (allowed & available_trait & can_receive & target_valid &
               (pirate != target))
    chosen_target = target_mask & success.unsqueeze(-1)
    after_food = food - chosen_target.to(dtype)
    after_light = light_food - (chosen_target & light.unsqueeze(-1)).to(dtype)
    selected_pirate = torch.where(success, pirate.to(dtype), torch.full_like(pirate, -1, dtype=dtype))
    new_food, new_light, new_fat, event = give_food(
        after_food, after_light, sleeping, animal_mask, traits, fat_stored,
        pair_first, pair_second, pair_trait, pair_mask, selected_pirate, light)
    last_round = torch.where(pirate_trait & success[:, None, None],
                             round_number[:, None, None], last_round)
    return new_food, new_light, new_fat, last_round, turn_changed | success, success, event
