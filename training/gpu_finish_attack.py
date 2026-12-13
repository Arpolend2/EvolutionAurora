"""Resolve a successful predator attack in the experimental GPU simulator."""

import torch

from gpu_compaction import _pack_many, compact_dead
from gpu_food_step import food_receivers, give_food
from gpu_pair_rules import process_pair_effects


def finish_eaten(state, allowed, pair_limit=None):
    """Resolve an eaten target, including scavenging and automatic pair effects.

    Requires a valid pending attack and an empty food-event queue. Board indices
    are flattened player/slot indices. Capacity errors roll the entire row back.
    """
    mask = state["animal_mask"]
    batch, players, capacity = mask.shape
    total = players * capacity
    device, dtype = mask.device, torch.float32
    indices = torch.arange(total, dtype=dtype, device=device).reshape(1, players, capacity)
    indices = indices.expand(batch, -1, -1)
    attacker = state["defense_attacker"].to(dtype)
    target = state["defense_target"].to(dtype)
    attacking = (indices == attacker[:, None, None]) & mask
    attacked = (indices == target[:, None, None]) & mask
    valid = (attacking.flatten(1).any(dim=-1) & attacked.flatten(1).any(dim=-1) &
             (attacker != target))
    apply = allowed & valid
    invalid = allowed & ~valid
    poisonous = ((state["trait_ids"] == 14).any(dim=-1) & attacked).flatten(1).any(dim=-1)
    poisoned = state["poisoned"] | (attacking & poisonous[:, None, None] & apply[:, None, None])
    survivors = mask & ~(attacked & apply[:, None, None])
    fields = (state["animal_cards"], indices, state["food"], state["light_food"],
              state["sleeping"], poisoned, state["predator_used"], state["trait_ids"],
              state["trait_cards"], state["fat_stored"], state["trait_last_round"],
              state["trait_last_turn"])
    pair_fields = (state["pair_cards"], state["pair_trait"], state["pair_last_turn"])
    (new_mask, packed, pairs, discard, discard_mask, capacity_error) = compact_dead(
        mask, survivors, fields, state["trait_cards"], state["pair_first"], state["pair_second"],
        state["pair_mask"], pair_fields, state["discard"], state["discard_mask"],
        pairs_before_animals=False)
    (cards, old_indices, food, light, sleeping, poisoned, predator_used, traits,
     trait_cards, fat, last_round, last_turn) = packed
    pair_first, pair_second, pair_mask, pair_cards, pair_trait, pair_last_turn = pairs
    active = apply & ~capacity_error
    flat_mask = new_mask.reshape(batch, total)
    flat_old = old_indices.reshape(batch, total)
    flat_positions = torch.arange(total, dtype=dtype, device=device)
    attacker_match = flat_mask & (flat_old == attacker.unsqueeze(-1))
    new_attacker = (attacker_match.to(dtype) * flat_positions).sum(dim=-1)
    new_attacker = torch.where(active, new_attacker, torch.full_like(new_attacker, -1))
    food, light = food.reshape(batch, total), light.reshape(batch, total)
    sleeping = sleeping.reshape(batch, total)
    traits = traits.reshape(batch, total, -1)
    fat = fat.reshape(batch, total, -1)
    event_capacity = pair_first.shape[1] + 3
    events = torch.full((batch, event_capacity), -1., dtype=dtype, device=device)
    event_mask = torch.zeros(batch, event_capacity, dtype=torch.bool, device=device)
    event_ids = torch.arange(event_capacity, dtype=dtype, device=device)

    def append_event(current, current_mask, animal, emitted):
        count = current_mask.to(dtype).sum(dim=-1)
        slot = (event_ids == count.unsqueeze(-1)) & emitted.unsqueeze(-1)
        return torch.where(slot, animal.to(current.dtype).unsqueeze(-1), current), current_mask | slot

    dark = torch.zeros(batch, dtype=torch.bool, device=device)
    for _ in range(2):
        food, light, fat, emitted = give_food(
            food, light, sleeping, flat_mask, traits, fat, pair_first, pair_second,
            pair_trait, pair_mask, new_attacker, dark)
        events, event_mask = append_event(events, event_mask, new_attacker, emitted)
    receive = food_receivers(food, sleeping, flat_mask, traits, fat,
                             pair_first, pair_second, pair_trait, pair_mask)
    scavenger = (traits == 7).any(dim=-1) & receive & active.unsqueeze(-1)
    owner = torch.div(flat_positions, capacity, rounding_mode="floor")
    attacker_owner = torch.div(attacker, capacity, rounding_mode="floor")
    distance = owner.unsqueeze(0) - attacker_owner.unsqueeze(-1)
    distance = torch.where(distance < 0, distance + players, distance)
    rank = distance * capacity + (flat_positions - owner * capacity)
    best = torch.where(scavenger, rank, torch.full_like(rank, total)).min(dim=-1).values
    chosen = scavenger & (rank == best.unsqueeze(-1))
    scavenger_index = (chosen.to(dtype) * flat_positions).sum(dim=-1)
    scavenger_index = torch.where(chosen.any(dim=-1), scavenger_index,
                                   torch.full_like(scavenger_index, -1))
    food, light, fat, emitted = give_food(
        food, light, sleeping, flat_mask, traits, fat, pair_first, pair_second,
        pair_trait, pair_mask, scavenger_index, dark)
    events, event_mask = append_event(events, event_mask, scavenger_index, emitted)
    (food, light, fat, pair_last_turn, _, _, _, supply, effect_error) = process_pair_effects(
        food, light, sleeping, flat_mask, owner.unsqueeze(0).expand(batch, -1), traits, fat,
        pair_first, pair_second, pair_trait, pair_mask, pair_last_turn, events, event_mask,
        torch.zeros_like(event_mask), state["food_supply"], state["feeding_turn"],
        attacker_owner, players, pair_limit)
    error = invalid | (apply & (capacity_error | effect_error))
    success = apply & ~error
    updated = {
        "animal_mask": new_mask, "animal_cards": cards, "food": food.reshape_as(mask),
        "light_food": light.reshape_as(mask), "sleeping": sleeping.reshape_as(mask),
        "poisoned": poisoned, "predator_used": predator_used,
        "trait_ids": traits.reshape_as(state["trait_ids"]), "trait_cards": trait_cards,
        "fat_stored": fat.reshape_as(state["fat_stored"]), "trait_last_round": last_round,
        "trait_last_turn": last_turn, "pair_first": pair_first, "pair_second": pair_second,
        "pair_mask": pair_mask, "pair_cards": pair_cards, "pair_trait": pair_trait,
        "pair_last_turn": pair_last_turn, "discard": discard, "discard_mask": discard_mask,
        "food_supply": supply, "action_done": state["action_done"] | success,
        "turn_changed": state["turn_changed"] | success,
        "defense_attacker": torch.full_like(state["defense_attacker"], -1),
        "defense_target": torch.full_like(state["defense_target"], -1),
    }
    result = dict(state)
    for name, value in updated.items():
        selection = success.view(-1, *([1] * (value.ndim - 1)))
        result[name] = torch.where(selection, value, state[name])
    return result, success, error


def finish_tail(state, choice_kind, choice_index, allowed, pair_limit=None):
    """Resolve a tail discard, feed the attacker once, and apply pair effects."""
    mask = state["animal_mask"]
    batch, players, capacity = mask.shape
    total = players * capacity
    device, dtype = mask.device, torch.float32
    board_ids = torch.arange(total, dtype=dtype, device=device).reshape(1, players, capacity)
    attacker = state["defense_attacker"].to(dtype)
    target = state["defense_target"].to(dtype)
    attacked = (board_ids == target[:, None, None]) & mask
    attacking = (board_ids == attacker[:, None, None]) & mask
    slots = torch.arange(state["trait_ids"].shape[-1], dtype=dtype, device=device)
    pair_ids = torch.arange(state["pair_mask"].shape[-1], dtype=dtype, device=device)
    trait_selected = (attacked.unsqueeze(-1) & (slots == choice_index[:, None, None, None]) &
                      (state["trait_cards"] != 0) & (choice_kind == 2)[:, None, None, None])
    pair_selected = (state["pair_mask"] & (pair_ids == choice_index.unsqueeze(-1)) &
                     ((state["pair_first"] == target.unsqueeze(-1)) |
                      (state["pair_second"] == target.unsqueeze(-1))) &
                     (choice_kind == 3).unsqueeze(-1))
    selected_card = ((state["trait_cards"] * trait_selected.to(dtype)).sum(dim=(1, 2, 3)) +
                     (state["pair_cards"] * pair_selected.to(dtype)).sum(dim=-1))
    valid = (attacked.flatten(1).any(dim=-1) & attacking.flatten(1).any(dim=-1) &
             (attacker != target) &
             (trait_selected.flatten(1).any(dim=-1) | pair_selected.any(dim=-1)))
    apply = allowed & valid
    defender = torch.div(target, capacity, rounding_mode="floor")
    owner = torch.arange(players, dtype=dtype, device=device)
    discards = state["discard"]
    counts = state["discard_mask"].to(dtype).sum(dim=-1)
    selected_owner = owner == defender.unsqueeze(-1)
    overflow = (selected_owner & (counts >= discards.shape[-1])).any(dim=-1)
    error = (allowed & ~valid) | (apply & overflow)
    active = apply & ~overflow
    trait_keep = (state["trait_cards"] != 0) & ~(trait_selected & active[:, None, None, None])
    trait_fields = ("trait_ids", "trait_cards", "fat_stored", "trait_last_round", "trait_last_turn")
    packed_traits = _pack_many(tuple(state[name].reshape(batch, total, -1)
                                    for name in trait_fields),
                               trait_keep.reshape(batch, total, -1))
    new_traits = {name: value.reshape_as(state[name])
                  for name, value in zip(trait_fields, packed_traits)}
    pair_keep = state["pair_mask"] & ~(pair_selected & active.unsqueeze(-1))
    pair_fields = ("pair_first", "pair_second", "pair_cards", "pair_trait", "pair_last_turn")
    packed_pairs = _pack_many(tuple(state[name].unsqueeze(1) for name in pair_fields),
                             pair_keep.unsqueeze(1))
    new_pairs = {name: value.squeeze(1) for name, value in zip(pair_fields, packed_pairs)}
    new_pair_mask = pair_ids < pair_keep.to(dtype).sum(dim=-1).unsqueeze(-1)
    discard_ids = torch.arange(discards.shape[-1], dtype=dtype, device=device)
    append = (selected_owner.unsqueeze(-1) & (discard_ids == counts.unsqueeze(-1)) &
              active[:, None, None])
    new_discard = torch.where(append, selected_card[:, None, None], discards)
    new_discard_mask = state["discard_mask"] | append
    food = state["food"].reshape(batch, total)
    light = state["light_food"].reshape(batch, total)
    sleeping = state["sleeping"].reshape(batch, total)
    flat_mask = mask.reshape(batch, total)
    traits = new_traits["trait_ids"].reshape(batch, total, -1)
    fat = new_traits["fat_stored"].reshape(batch, total, -1)
    gated_attacker = torch.where(active, attacker, torch.full_like(attacker, -1))
    food, light, fat, emitted = give_food(
        food, light, sleeping, flat_mask, traits, fat, new_pairs["pair_first"],
        new_pairs["pair_second"], new_pairs["pair_trait"], new_pair_mask,
        gated_attacker, torch.zeros(batch, dtype=torch.bool, device=device))
    event_capacity = state["pair_mask"].shape[1] + 1
    event_ids = torch.arange(event_capacity, dtype=dtype, device=device)
    event_mask = (event_ids == 0).unsqueeze(0) & emitted.unsqueeze(-1)
    events = torch.where(event_mask, gated_attacker.unsqueeze(-1),
                         torch.full((batch, event_capacity), -1., dtype=dtype, device=device))
    flat_owner = torch.div(board_ids.reshape(-1), capacity, rounding_mode="floor")
    attacker_owner = torch.div(attacker, capacity, rounding_mode="floor")
    food, light, fat, pair_last, _, _, _, supply, effect_error = process_pair_effects(
        food, light, sleeping, flat_mask, flat_owner.unsqueeze(0).expand(batch, -1),
        traits, fat, new_pairs["pair_first"], new_pairs["pair_second"], new_pairs["pair_trait"],
        new_pair_mask, new_pairs["pair_last_turn"], events, event_mask, torch.zeros_like(event_mask),
        state["food_supply"], state["feeding_turn"], attacker_owner, players, pair_limit)
    error = error | (active & effect_error)
    success = active & ~effect_error
    updated = dict(new_traits)
    updated.update(new_pairs)
    updated.update({
        "pair_mask": new_pair_mask, "pair_last_turn": pair_last,
        "food": food.reshape_as(mask), "light_food": light.reshape_as(mask),
        "fat_stored": fat.reshape_as(state["fat_stored"]),
        "discard": new_discard, "discard_mask": new_discard_mask,
        "food_supply": supply, "action_done": state["action_done"] | success,
        "turn_changed": state["turn_changed"] | success,
        "defense_attacker": torch.full_like(state["defense_attacker"], -1),
        "defense_target": torch.full_like(state["defense_target"], -1),
    })
    result = dict(state)
    for name, value in updated.items():
        selection = success.view(-1, *([1] * (value.ndim - 1)))
        result[name] = torch.where(selection, value, state[name])
    return result, success, error
