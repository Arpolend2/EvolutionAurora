"""Pair-effect option enumeration for batched experimental games."""

import torch

from gpu_food_step import food_receivers, give_food


def _first_source_events(eligible, source, first, second, animal_count):
    """Keep the first eligible event per pair and source animal."""
    valid_source = (source >= 0) & (source < animal_count) & (source == torch.floor(source))
    from_first = source == first
    from_second = source == second
    first_count = (eligible & from_first).to(torch.float32).cumsum(dim=1)
    second_count = (eligible & from_second).to(torch.float32).cumsum(dim=1)
    return (eligible & valid_source &
            ((from_first & (first_count == 1)) | (from_second & (second_count == 1))))


def pair_options(food, sleeping, animal_mask, owners, traits, fat_stored,
                 pair_first, pair_second, pair_trait, pair_mask, pair_last_turn,
                 events, event_mask, event_supply, food_supply, feeding_turn,
                 active_player, player_count):
    """Return the available event/pair options in original engine order.

    The result has shape ``[batch, event_capacity, pair_capacity]``; the
    caller chooses the first true entry in event-major order.
    """
    dtype, device = food.dtype, food.device
    receiving = food_receivers(food, sleeping, animal_mask, traits, fat_stored,
                               pair_first, pair_second, pair_trait, pair_mask)
    source = events.unsqueeze(-1)
    first = pair_first.unsqueeze(1)
    second = pair_second.unsqueeze(1)
    partner = torch.where(source == first, second, first)
    valid_partner = ((partner >= 0) & (partner < food.shape[1]) &
                     (partner == torch.floor(partner)))
    partner_index = partner.clamp(min=0, max=food.shape[1] - 1).long().flatten(1)
    partner_can_receive = receiving.gather(1, partner_index).reshape_as(partner) & valid_partner
    partner_owner = torch.where(
        valid_partner, owners.gather(1, partner_index).reshape_as(partner), 0)
    interaction = pair_trait == 11
    cooperative = pair_trait == 3
    eligible = (event_mask.unsqueeze(-1) & pair_mask.unsqueeze(1) &
                ((source == first) | (source == second)) &
                (pair_last_turn != feeding_turn.unsqueeze(-1)).unsqueeze(1) &
                (cooperative | interaction).unsqueeze(1) & partner_can_receive &
                (~interaction.unsqueeze(1) |
                 (event_supply.unsqueeze(-1) & (food_supply > 0)[:, None, None])))
    eligible = _first_source_events(eligible, source, first, second, food.shape[1])
    distance = partner_owner - active_player.to(dtype)[:, None, None]
    distance = torch.where(distance < 0, distance + player_count, distance)
    best = torch.where(eligible, distance, torch.full_like(distance, player_count))
    best = best.flatten(start_dim=1).min(dim=1).values
    return eligible & (distance == best[:, None, None]), partner


def resolve_first_pair(food, light_food, sleeping, animal_mask, traits, fat_stored,
                       pair_first, pair_second, pair_trait, pair_mask, pair_last_turn,
                       events, event_mask, event_supply, food_supply, feeding_turn,
                       options, partners):
    """Resolve the first eligible pair, or report queue overflow without mutation."""
    dtype, device = food.dtype, food.device
    batch, event_capacity, pair_capacity = options.shape
    option_indices = torch.arange(event_capacity * pair_capacity, dtype=dtype, device=device)
    chosen = torch.where(options.flatten(start_dim=1), option_indices,
                         torch.full_like(options.flatten(start_dim=1), event_capacity * pair_capacity,
                                         dtype=dtype)).min(dim=-1).values
    exists = chosen < event_capacity * pair_capacity
    event_number = torch.div(chosen, pair_capacity, rounding_mode="floor")
    pair_number = chosen - event_number * pair_capacity
    event_count = event_mask.to(dtype).sum(dim=-1)
    apply = exists & (event_count < event_capacity)
    p = torch.arange(pair_capacity, dtype=dtype, device=device)
    q = torch.arange(event_capacity, dtype=dtype, device=device)
    chosen_pair = p == pair_number.unsqueeze(-1)
    chosen_event = q == event_number.unsqueeze(-1)
    chosen_option = chosen_event.unsqueeze(-1) & chosen_pair.unsqueeze(1)
    partner = (partners * chosen_option.to(dtype)).sum(dim=(1, 2))
    interaction = ((pair_trait == 11) & chosen_pair).any(dim=-1)
    target = torch.where(apply, partner, torch.full_like(partner, -1))
    new_food, new_light, new_fat, success = give_food(
        food, light_food, sleeping, animal_mask, traits, fat_stored,
        pair_first, pair_second, pair_trait, pair_mask, target, interaction)
    slot = (q == event_count.unsqueeze(-1)) & success.unsqueeze(-1)
    events = torch.where(slot, partner.unsqueeze(-1), events)
    event_supply = torch.where(slot, interaction.unsqueeze(-1), event_supply)
    event_mask = event_mask | slot
    pair_last_turn = torch.where(chosen_pair & success.unsqueeze(-1),
                                 feeding_turn.unsqueeze(-1), pair_last_turn)
    food_supply = food_supply - (success & interaction).to(food_supply.dtype)
    error = exists & (~apply | ~success)
    return (new_food, new_light, new_fat, pair_last_turn, events, event_mask,
            event_supply, food_supply, success, error)


def process_pair_effects(food, light_food, sleeping, animal_mask, owners, traits,
                         fat_stored, pair_first, pair_second, pair_trait, pair_mask,
                         pair_last_turn, events, event_mask, event_supply, food_supply,
                         feeding_turn, active_player, player_count, pair_limit=None):
    """Resolve the chain within the occupied pair prefix of event-emitting rows.

    A supplied prefix bounds the number of resolutions: each pair can fire only
    once per feeding turn. Empty and single-pair prefixes need no host check.
    """
    capacity = pair_first.shape[1]
    if pair_limit is not None and not 0 <= pair_limit <= capacity:
        raise ValueError("pair_limit must fit the pair capacity")
    initial = (food, light_food, fat_stored, pair_last_turn,
               events, event_mask, event_supply, food_supply)
    iterations = capacity if pair_limit is None else pair_limit
    if 0 < iterations < capacity:
        pair_first, pair_second, pair_trait, pair_mask, pair_last_turn = (
            value[:, :iterations] for value in (
                pair_first, pair_second, pair_trait, pair_mask, pair_last_turn))
    error = torch.zeros_like(food_supply, dtype=torch.bool)
    for iteration in range(iterations):
        options, partners = pair_options(
            food, sleeping, animal_mask, owners, traits, fat_stored,
            pair_first, pair_second, pair_trait, pair_mask, pair_last_turn,
            events, event_mask, event_supply, food_supply, feeding_turn,
            active_player, player_count)
        options = options & ~error[:, None, None]
        if pair_limit is None and not options.any().item():
            break
        result = resolve_first_pair(
            food, light_food, sleeping, animal_mask, traits, fat_stored,
            pair_first, pair_second, pair_trait, pair_mask, pair_last_turn,
            events, event_mask, event_supply, food_supply, feeding_turn, options, partners)
        (food, light_food, fat_stored, pair_last_turn,
         events, event_mask, event_supply, food_supply, _, step_error) = result
        error = error | step_error
    if 0 < iterations < capacity:
        pair_last_turn = torch.cat((pair_last_turn, initial[3][:, iterations:]), dim=-1)
    event_mask = torch.zeros_like(event_mask)
    events = torch.full_like(events, -1)
    event_supply = torch.zeros_like(event_supply)
    updated = (food, light_food, fat_stored, pair_last_turn,
               events, event_mask, event_supply, food_supply)
    restored = tuple(torch.where(error.view(-1, *([1] * (value.ndim - 1))), before, value)
                     for value, before in zip(updated, initial))
    return restored + (error,)
