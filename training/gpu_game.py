"""Experimental, batched GPU game state and phase transitions."""

import torch

from gpu_deck_rules import create_deck, deal_initial
from gpu_development_rules import advance_development
from gpu_development_step import apply_development
from gpu_feeding_turns import begin_feeding, food_from_dice
from gpu_round_step import begin_next_round, finish_round_state


def new_games(player_count, batch_size, device):
    """Create independent games with capacities bounded by the base deck size."""
    deck, catalog = create_deck(player_count, batch_size, device)
    capacity = deck.shape[1]
    initial_hands, deck_count = deal_initial(deck, player_count)
    dtype = deck.dtype
    shape = (batch_size, player_count, capacity)
    trait_shape = (*shape, capacity)
    board = lambda: torch.zeros(shape, dtype=dtype, device=device)
    board_bool = lambda: torch.zeros(shape, dtype=torch.bool, device=device)
    batch = lambda: torch.zeros(batch_size, dtype=dtype, device=device)
    batch_bool = lambda: torch.zeros(batch_size, dtype=torch.bool, device=device)
    pairs = lambda: torch.zeros(batch_size, capacity, dtype=dtype, device=device)
    hands = torch.cat((initial_hands, torch.zeros(batch_size, player_count, capacity - 6,
                                                 dtype=dtype, device=device)), dim=-1)
    hand_mask = torch.arange(capacity, dtype=dtype, device=device) < 6
    hand_mask = hand_mask.view(1, 1, -1).expand(batch_size, player_count, -1).clone()
    ids = torch.arange(catalog.shape[0], dtype=dtype, device=device)
    hand_traits = torch.matmul((hands.unsqueeze(-1) == ids).to(dtype), catalog)
    first = torch.randint(player_count, (batch_size,), device=device).to(dtype)
    state = {
        "deck": deck, "deck_count": deck_count, "hands": hands,
        "hand_traits": hand_traits, "hand_mask": hand_mask,
        "animal_mask": board_bool(), "animal_cards": board(), "food": board(),
        "light_food": board(), "sleeping": board_bool(), "poisoned": board_bool(),
        "predator_used": board_bool(),
        "trait_ids": torch.zeros(trait_shape, dtype=dtype, device=device),
        "trait_cards": torch.zeros(trait_shape, dtype=dtype, device=device),
        "fat_stored": torch.zeros(trait_shape, dtype=torch.bool, device=device),
        "trait_last_round": torch.full(trait_shape, -2., dtype=dtype, device=device),
        "trait_last_turn": torch.full(trait_shape, -1., dtype=dtype, device=device),
        "pair_first": pairs(), "pair_second": pairs(), "pair_cards": pairs(),
        "pair_trait": pairs(), "pair_last_turn": torch.full(
            (batch_size, capacity), -1., dtype=dtype, device=device),
        "pair_mask": torch.zeros(batch_size, capacity, dtype=torch.bool, device=device),
        "discard": torch.zeros(batch_size, player_count, capacity, dtype=dtype, device=device),
        "discard_mask": torch.zeros(batch_size, player_count, capacity, dtype=torch.bool, device=device),
        "scores": torch.zeros(batch_size, player_count, dtype=dtype, device=device),
        "passed": torch.zeros(batch_size, player_count, dtype=torch.bool, device=device),
        "round": torch.ones(batch_size, dtype=dtype, device=device),
        "first_player": first, "active_player": first.clone(),
        "feeding_turn": batch(), "food_supply": batch(), "final_round": batch_bool(),
        "game_finished": batch_bool(), "consecutive_passes": batch(),
        "action_done": batch_bool(), "turn_changed": batch_bool(),
        "defense_attacker": torch.full((batch_size,), -1., dtype=dtype, device=device),
        "defense_target": torch.full((batch_size,), -1., dtype=dtype, device=device),
        "defense_original_target": torch.full((batch_size,), -1., dtype=dtype, device=device),
        "defense_fast_used": batch_bool(), "defense_original_fast_used": batch_bool(),
        "defense_redirected": batch_bool(),
        "phase": batch(), "stage": batch(), "error": batch_bool(),
    }
    return state, catalog


def development_step(state, kind, card, first, second, prop, legal, enabled, dice):
    """Apply mask-validated actions; invalid rows retain their state and report errors."""
    wrong_stage = (state["stage"] != 0) | state["game_finished"] | state["error"]
    kind = torch.where(enabled, kind, torch.full_like(kind, 3))
    result = apply_development(
        state["hands"], state["hand_traits"], state["hand_mask"], state["animal_cards"],
        state["animal_mask"], state["trait_ids"], state["trait_cards"],
        state["pair_first"], state["pair_second"], state["pair_trait"], state["pair_cards"],
        state["pair_mask"], state["active_player"], kind, card, first, second, prop,
        (legal & ~wrong_stage) | ~enabled)
    names = ("hands", "hand_traits", "hand_mask", "animal_cards", "animal_mask",
             "trait_ids", "trait_cards", "pair_first", "pair_second", "pair_trait",
             "pair_cards", "pair_mask")
    values, raw_error = result[:-1], result[-1]
    error = enabled & raw_error
    active = enabled & ~raw_error
    changed = {name: value for name, value in zip(names, values)}
    new_trait = (changed["trait_cards"] != 0) & (state["trait_cards"] == 0) & active[:, None, None, None]
    changed["trait_last_round"] = torch.where(
        new_trait, torch.full_like(state["trait_last_round"], -2), state["trait_last_round"])
    changed["trait_last_turn"] = torch.where(
        new_trait, torch.full_like(state["trait_last_turn"], -1), state["trait_last_turn"])
    new_pair = changed["pair_mask"] & ~state["pair_mask"] & active.unsqueeze(-1)
    changed["pair_last_turn"] = torch.where(
        new_pair, torch.full_like(state["pair_last_turn"], -1), state["pair_last_turn"])
    players = state["passed"].shape[1]
    ids = torch.arange(players, dtype=state["active_player"].dtype, device=kind.device)
    passing = active & (kind == 3)
    passed = state["passed"] | ((ids == state["active_player"].unsqueeze(-1)) & passing.unsqueeze(-1))
    hand_count = changed["hand_mask"].to(state["hands"].dtype).sum(dim=-1)
    passed, finished, next_player = advance_development(
        hand_count, passed, state["active_player"], state["first_player"])
    transition = active & finished
    food, invalid_dice = food_from_dice(dice, players)
    error = error | (transition & invalid_dice)
    active = active & ~error
    transition = transition & ~error
    (feeding_player, feeding_turn, _, consecutive, done, turn_changed) = begin_feeding(
        state["first_player"], state["feeding_turn"], state["food_supply"],
        state["consecutive_passes"], state["action_done"], state["turn_changed"])
    changed.update({
        "passed": passed, "active_player": torch.where(transition, feeding_player, next_player),
        "feeding_turn": torch.where(transition, feeding_turn, state["feeding_turn"]),
        "food_supply": torch.where(transition, food, state["food_supply"]),
        "consecutive_passes": torch.where(transition, consecutive, state["consecutive_passes"]),
        "action_done": torch.where(transition, done, state["action_done"]),
        "turn_changed": torch.where(transition, turn_changed, state["turn_changed"]),
        "phase": torch.where(transition, torch.ones_like(state["phase"]), state["phase"]),
        "stage": torch.where(transition, torch.ones_like(state["stage"]), state["stage"]),
    })
    updated = dict(state)
    for name, value in changed.items():
        selection = active.view(-1, *([1] * (value.ndim - 1)))
        updated[name] = torch.where(selection, value, state[name])
    updated["error"] = state["error"] | error
    return updated, active, error


def complete_round(state, catalog, enabled):
    """Finish selected rounds and prepare another development phase when needed."""
    invalid = enabled & ((state["stage"] != 2) | state["game_finished"] | state["error"])
    result, winners, success, error = finish_round_state(state, catalog, enabled & ~invalid)
    result, continuing = begin_next_round(result, success)
    result["phase"] = torch.where(continuing, torch.zeros_like(state["phase"]), state["phase"])
    finished = success & result["game_finished"]
    result["stage"] = torch.where(
        continuing, torch.zeros_like(state["stage"]),
        torch.where(finished, torch.full_like(state["stage"], 3), state["stage"]))
    result["error"] = state["error"] | invalid | error
    return result, winners & finished.unsqueeze(-1), success, invalid | error
