"""Composed feeding actions for the experimental batched simulator."""

import torch

from gpu_food_step import feed_from_supply, steal_food
from gpu_pair_rules import process_pair_effects


def feed_and_resolve(food, light_food, sleeping, animal_mask, owners, traits,
                     fat_stored, pair_first, pair_second, pair_trait, pair_mask,
                     pair_last_turn, target, active_player, supply, action_done,
                     turn_changed, feeding_turn, allowed, player_count, pair_limit=None):
    """Feed from supply and resolve its complete pair-effect chain.

    Requires an empty food-event queue. Capacity is one initial event plus one
    event per pair. Overflow or inconsistent state rolls the entire row back.
    """
    initial = (food, light_food, fat_stored, pair_last_turn, supply, action_done, turn_changed)
    feed = feed_from_supply(food, light_food, sleeping, animal_mask, owners, traits,
                            fat_stored, pair_first, pair_second, pair_trait, pair_mask,
                            target, active_player, supply, action_done, turn_changed, allowed)
    food, light_food, fat_stored, supply, action_done, turn_changed, success = feed
    events = torch.full((food.shape[0], pair_first.shape[1] + 1), -1,
                        dtype=food.dtype, device=food.device)
    slots = torch.arange(events.shape[1], dtype=food.dtype, device=food.device)
    first = slots == 0
    events = torch.where(first.unsqueeze(0) & success.unsqueeze(-1),
                         target.to(food.dtype).unsqueeze(-1), events)
    event_mask = first.unsqueeze(0) & success.unsqueeze(-1)
    result = process_pair_effects(food, light_food, sleeping, animal_mask, owners, traits,
                                  fat_stored, pair_first, pair_second, pair_trait, pair_mask,
                                  pair_last_turn, events, event_mask, event_mask,
                                  supply, feeding_turn, active_player, player_count, pair_limit)
    food, light_food, fat_stored, pair_last_turn, _, _, _, supply, error = result
    updated = (food, light_food, fat_stored, pair_last_turn, supply, action_done, turn_changed)
    restored = tuple(torch.where(error.view(-1, *([1] * (value.ndim - 1))), before, value)
                     for value, before in zip(updated, initial))
    return restored + (success & ~error, error)


def steal_and_resolve(food, light_food, sleeping, animal_mask, owners, traits, fat_stored,
                      trait_last_round, pair_first, pair_second, pair_trait, pair_mask,
                      pair_last_turn, pirate, target, active_player, round_number, light,
                      supply, turn_changed, feeding_turn, allowed, player_count, pair_limit=None):
    """Apply piracy and resolve its complete pair-effect chain."""
    initial = (food, light_food, fat_stored, trait_last_round, pair_last_turn, supply, turn_changed)
    food, light_food, fat_stored, trait_last_round, turn_changed, success, emitted = steal_food(
        food, light_food, sleeping, animal_mask, owners, traits, fat_stored, trait_last_round,
        pair_first, pair_second, pair_trait, pair_mask, pirate, target, active_player,
        round_number, light, turn_changed, allowed)
    event_capacity = pair_first.shape[1] + 1
    ids = torch.arange(event_capacity, dtype=food.dtype, device=food.device)
    event_mask = (ids == 0).unsqueeze(0) & emitted.unsqueeze(-1)
    events = torch.where(event_mask, pirate.to(food.dtype).unsqueeze(-1),
                         torch.full((food.shape[0], event_capacity), -1.,
                                    dtype=food.dtype, device=food.device))
    result = process_pair_effects(
        food, light_food, sleeping, animal_mask, owners, traits, fat_stored,
        pair_first, pair_second, pair_trait, pair_mask, pair_last_turn,
        events, event_mask, torch.zeros_like(event_mask), supply, feeding_turn,
        active_player, player_count, pair_limit)
    food, light_food, fat_stored, pair_last_turn, _, _, _, supply, error = result
    updated = (food, light_food, fat_stored, trait_last_round, pair_last_turn, supply, turn_changed)
    restored = tuple(torch.where(error.view(-1, *([1] * (value.ndim - 1))), before, value)
                     for value, before in zip(updated, initial))
    return restored + (success & ~error, error)
