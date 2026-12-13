"""Feeding-phase transitions for batched experimental games."""

import torch


def begin_feeding(first_player, feeding_turn, food_supply, consecutive_passes,
                  action_done, turn_changed):
    """Prepare a fresh feeding phase and return the active player."""
    return (first_player, feeding_turn + 1, torch.zeros_like(food_supply),
            torch.zeros_like(consecutive_passes), torch.zeros_like(action_done),
            torch.zeros_like(turn_changed))


def food_from_dice(dice, player_count):
    """Return the food supply and invalid-roll mask for two through four players."""
    if player_count not in (2, 3, 4):
        raise ValueError("player_count must be 2, 3, or 4")
    if dice.ndim != 2 or dice.shape[1] != 2:
        raise ValueError("dice must have shape [batch, 2]")
    first, second = dice[:, 0], dice[:, 1]
    invalid = (first < 1) | (first > 6) | (first != torch.floor(first))
    if player_count != 2:
        invalid = invalid | (second < 1) | (second > 6) | (second != torch.floor(second))
    total = first + (second if player_count != 2 else 0)
    if player_count != 3:
        total = total + 2
    return total, invalid


def pass_feeding(state, legal, enabled):
    """Pass selected feeding turns; stage 2 requests end-of-round processing."""
    players = state["passed"].shape[1]
    invalid = enabled & (~legal | (state["stage"] != 1) |
                         state["game_finished"] | state["error"])
    success = enabled & ~invalid
    passes = torch.where(state["turn_changed"], torch.zeros_like(state["consecutive_passes"]),
                         state["consecutive_passes"] + 1)
    finished = success & (passes >= players)
    continuing = success & ~finished
    next_player = state["active_player"] + 1
    next_player = torch.where(next_player >= players, next_player - players, next_player)
    result = dict(state)
    result["consecutive_passes"] = torch.where(success, passes, state["consecutive_passes"])
    result["active_player"] = torch.where(continuing, next_player, state["active_player"])
    result["feeding_turn"] = state["feeding_turn"] + continuing.to(state["feeding_turn"].dtype)
    result["action_done"] = torch.where(continuing, torch.zeros_like(state["action_done"]),
                                         state["action_done"])
    result["turn_changed"] = torch.where(continuing, torch.zeros_like(state["turn_changed"]),
                                          state["turn_changed"])
    result["stage"] = torch.where(finished, torch.full_like(state["stage"], 2), state["stage"])
    result["error"] = state["error"] | invalid
    return result, success, invalid
