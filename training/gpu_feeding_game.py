"""Apply selected non-combat feeding actions to batched game states."""

import torch

from gpu_activate_step import activate_trait
from gpu_feeding_step import feed_and_resolve, steal_and_resolve
from gpu_food_step import use_fat


def feeding_step(state, kind, first, second, trait, amount, light, legal, enabled,
                 branch_flags=None, pair_limit=None):
    """Apply mask-validated feed, activation, fat or piracy actions transactionally.

    Animal indices are absolute flattened board slots, not observation indices.
    Attack and pass are handled by separate transitions.
    """
    batch, players, capacity = state["animal_mask"].shape
    total = players * capacity
    dtype, device = state["food"].dtype, state["food"].device
    owners = torch.arange(players, dtype=dtype, device=device).view(1, players, 1)
    owners = owners.expand(batch, -1, capacity).reshape(batch, total)
    flatten = lambda name: state[name].reshape(batch, total, *state[name].shape[3:])
    food, light_food = flatten("food"), flatten("light_food")
    sleeping, animal_mask = flatten("sleeping"), flatten("animal_mask")
    traits, fat = flatten("trait_ids"), flatten("fat_stored")
    last_turn, last_round = flatten("trait_last_turn"), flatten("trait_last_round")
    pair_first, pair_second = state["pair_first"], state["pair_second"]
    pair_trait, pair_mask = state["pair_trait"], state["pair_mask"]
    pair_last = state["pair_last_turn"]
    valid = (enabled & legal & (state["stage"] == 1) & ~state["game_finished"] &
             ~state["error"])
    feed = valid & (kind == 4)
    activation = valid & (kind == 6) & ((trait == 12) | (trait == 13))
    fat_action = valid & (kind == 7)
    piracy = valid & (kind == 8)
    if branch_flags is None:
        has_feed, has_activation, has_fat, has_piracy = torch.stack(
            (feed, activation, fat_action, piracy)).any(dim=1).cpu().tolist()
    else:
        has_feed, has_activation, has_fat, has_piracy = branch_flags
    empty = torch.zeros_like(valid)

    fed_food, fed_light, fed_fat, fed_pair_last = food, light_food, fat, pair_last
    fed_supply, fed_done, fed_changed = state["food_supply"], state["action_done"], state["turn_changed"]
    fed_success = fed_error = empty
    if has_feed:
        fed = feed_and_resolve(
            food, light_food, sleeping, animal_mask, owners, traits, fat,
            pair_first, pair_second, pair_trait, pair_mask, pair_last,
            first, state["active_player"], state["food_supply"], state["action_done"],
            state["turn_changed"], state["feeding_turn"], feed, players, pair_limit)
        (fed_food, fed_light, fed_fat, fed_pair_last, fed_supply,
         fed_done, fed_changed, fed_success, fed_error) = fed

    active_sleeping, active_last_turn, active_last_round = sleeping, last_turn, last_round
    active_supply, active_changed, active_success = state["food_supply"], state["turn_changed"], empty
    if has_activation:
        animal_id = torch.arange(total, dtype=dtype, device=device)
        slot_id = torch.arange(traits.shape[-1], dtype=dtype, device=device)
        selected = (animal_id == first.to(dtype).unsqueeze(-1)).unsqueeze(-1)
        matches = selected & (traits == trait.to(dtype)[:, None, None])
        selected_slot = torch.where(matches, slot_id, torch.full_like(traits, traits.shape[-1]))
        selected_slot = selected_slot.flatten(1).min(dim=1).values
        activated = activate_trait(
            sleeping, animal_mask, owners, traits, last_turn, last_round,
            first, selected_slot, state["active_player"], state["feeding_turn"],
            state["round"], state["final_round"], state["food_supply"],
            state["turn_changed"], activation)
        (active_sleeping, active_last_turn, active_last_round, active_supply,
         active_changed, active_success) = activated

    fat_food, fat_stored = food, fat
    fat_done, fat_changed, fat_success = state["action_done"], state["turn_changed"], empty
    if has_fat:
        fat_result = use_fat(food, sleeping, animal_mask, owners, traits, fat, first,
                             state["active_player"], amount, state["action_done"],
                             state["turn_changed"], fat_action)
        fat_food, fat_stored, fat_done, fat_changed, fat_success = fat_result

    stolen_food, stolen_light, stolen_fat, stolen_last_round = food, light_food, fat, last_round
    stolen_pair_last, stolen_supply, stolen_changed = pair_last, state["food_supply"], state["turn_changed"]
    stolen_success = stolen_error = empty
    if has_piracy:
        stolen = steal_and_resolve(
            food, light_food, sleeping, animal_mask, owners, traits, fat, last_round,
            pair_first, pair_second, pair_trait, pair_mask, pair_last,
            first, second, state["active_player"], state["round"], light,
            state["food_supply"], state["turn_changed"], state["feeding_turn"], piracy, players,
            pair_limit)
        (stolen_food, stolen_light, stolen_fat, stolen_last_round, stolen_pair_last,
         stolen_supply, stolen_changed, stolen_success, stolen_error) = stolen

    success = fed_success | active_success | fat_success | stolen_success
    error = enabled & (~success | fed_error | stolen_error)
    success = success & ~error
    result = dict(state)

    def update(name, candidates):
        value = state[name]
        flat = flatten(name) if value.ndim >= 3 else value
        for present, selected_rows, candidate in candidates:
            if not present:
                continue
            mask = (selected_rows & success).view(-1, *([1] * (flat.ndim - 1)))
            flat = torch.where(mask, candidate, flat)
        result[name] = flat.reshape_as(value)

    update("food", ((has_feed, feed, fed_food), (has_fat, fat_action, fat_food),
                    (has_piracy, piracy, stolen_food)))
    update("light_food", ((has_feed, feed, fed_light), (has_piracy, piracy, stolen_light)))
    update("fat_stored", ((has_feed, feed, fed_fat), (has_fat, fat_action, fat_stored),
                          (has_piracy, piracy, stolen_fat)))
    update("sleeping", ((has_activation, activation, active_sleeping),))
    update("trait_last_turn", ((has_activation, activation, active_last_turn),))
    update("trait_last_round", ((has_activation, activation, active_last_round),
                                (has_piracy, piracy, stolen_last_round)))
    update("pair_last_turn", ((has_feed, feed, fed_pair_last), (has_piracy, piracy, stolen_pair_last)))
    update("food_supply", ((has_feed, feed, fed_supply), (has_activation, activation, active_supply),
                           (has_piracy, piracy, stolen_supply)))
    update("action_done", ((has_feed, feed, fed_done), (has_fat, fat_action, fat_done)))
    update("turn_changed", ((has_feed, feed, fed_changed), (has_activation, activation, active_changed),
                            (has_fat, fat_action, fat_changed), (has_piracy, piracy, stolen_changed)))
    result["error"] = state["error"] | error
    return result, success, error
