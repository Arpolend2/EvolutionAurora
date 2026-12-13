"""Composed end-of-round transition for the experimental GPU simulator."""

import torch

from gpu_compaction import compact_dead
from gpu_deck_rules import deal_after_round
from gpu_round_rules import finish_round, next_round, round_winners


def finish_round_state(state, catalog, allowed):
    """Score, remove dead animals, discard cards and deal in engine order."""
    mask = state["animal_mask"]
    batch, players, animal_capacity = mask.shape
    dtype, device = torch.float32, mask.device
    total = players * animal_capacity
    owners = torch.arange(players, dtype=dtype, device=device).view(1, players, 1)
    owners = owners.expand(batch, -1, animal_capacity).reshape(batch, total)
    survivors, _, scores, _ = finish_round(
        state["food"].reshape(batch, total), state["sleeping"].reshape(batch, total),
        state["poisoned"].reshape(batch, total), state["trait_ids"].reshape(batch, total, -1),
        owners, mask.reshape(batch, total), state["pair_first"], state["pair_second"],
        state["pair_mask"], players)
    survivors = survivors.reshape_as(mask)
    names = ("animal_cards", "food", "light_food", "sleeping", "poisoned",
             "predator_used", "trait_ids", "trait_cards", "fat_stored",
             "trait_last_round", "trait_last_turn")
    pair_names = ("pair_cards", "pair_trait", "pair_last_turn")
    fields = tuple(state[name] for name in names)
    pair_fields = tuple(state[name] for name in pair_names)
    new_mask, packed, pairs, discard, discard_mask, discard_error = compact_dead(
        mask, survivors, fields, state["trait_cards"], state["pair_first"],
        state["pair_second"], state["pair_mask"], pair_fields,
        state["discard"], state["discard_mask"])
    can_deal = allowed & ~discard_error & ~state["final_round"]
    draw_count = torch.where(can_deal, state["deck_count"], torch.zeros_like(state["deck_count"]))
    hands, hand_mask, deck_count, hand_error = deal_after_round(
        state["deck"], draw_count, state["hands"], state["hand_mask"],
        new_mask.to(dtype).sum(dim=-1), state["first_player"])
    deck_count = torch.where(can_deal, deck_count, state["deck_count"])
    card_ids = torch.arange(catalog.shape[0], dtype=dtype, device=device)
    card_selection = hands.unsqueeze(-1) == card_ids
    hand_traits = torch.matmul(card_selection.to(dtype), catalog.to(dtype))
    invalid_cards = (hand_mask & ((hands < 1) | (hands >= catalog.shape[0]) |
                                 (hands != torch.floor(hands)))).flatten(1).any(dim=-1)
    error = allowed & (discard_error | hand_error | invalid_cards)
    success = allowed & ~error
    pair_first, pair_second, pair_mask = pairs[:3]
    updated = {name: value for name, value in zip(names, packed)}
    updated.update({name: value for name, value in zip(pair_names, pairs[3:])})
    updated.update({
        "animal_mask": new_mask, "pair_first": pair_first, "pair_second": pair_second,
        "pair_mask": pair_mask, "discard": discard, "discard_mask": discard_mask,
        "hands": hands, "hand_traits": hand_traits, "hand_mask": hand_mask,
        "deck_count": deck_count, "scores": scores,
        "passed": torch.zeros_like(state["passed"]), "game_finished": state["final_round"],
    })
    result = dict(state)
    for name, value in updated.items():
        selection = success.view(-1, *([1] * (value.ndim - 1)))
        result[name] = torch.where(selection, value, state[name])
    winners = round_winners(result["scores"], result["discard_mask"]) & success.unsqueeze(-1)
    return result, winners, success, error


def begin_next_round(state, allowed):
    """Reset an unfinished result row for development."""
    enabled = allowed & ~state["game_finished"]
    result = next_round(
        state["round"], state["first_player"], state["active_player"], state["deck_count"],
        state["final_round"], ~enabled, state["passed"], state["food"], state["light_food"],
        state["predator_used"], state["poisoned"], state["sleeping"], state["consecutive_passes"],
        state["action_done"], state["turn_changed"], state["food_supply"])
    names = ("round", "first_player", "active_player", "final_round", "passed", "food",
             "light_food", "predator_used", "poisoned", "sleeping", "consecutive_passes",
             "action_done", "turn_changed", "food_supply")
    updated = dict(state)
    updated.update(zip(names, result))
    return updated, enabled
