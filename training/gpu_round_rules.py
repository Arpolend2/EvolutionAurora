"""Batched end-of-round rules for the experimental GPU simulator."""

import torch


def round_winners(scores, discard_mask):
    """Resolve ties on score using the number of discarded cards."""
    best = scores == scores.max(dim=-1, keepdim=True).values
    discarded = discard_mask.to(scores.dtype).sum(dim=-1)
    best_discard = torch.where(best, discarded, torch.full_like(discarded, -1)).max(
        dim=-1, keepdim=True).values
    return best & (discarded == best_discard)


def next_round(round_number, first_player, active_player, deck_count, final_round,
               finished, passed, food, light_food, predator_used, poisoned, sleeping,
               consecutive_passes, action_done, turn_changed, food_supply):
    """Reset per-round fields for unfinished games without changing finished rows."""
    player_count = passed.shape[1]
    new_first = first_player + 1
    new_first = torch.where(new_first >= player_count, new_first - player_count, new_first)
    continuing = ~finished
    player_rows = continuing.unsqueeze(-1)
    animal_rows = continuing.view(-1, 1, 1)
    return (
        torch.where(continuing, round_number + 1, round_number),
        torch.where(continuing, new_first, first_player),
        torch.where(continuing, new_first, active_player),
        torch.where(continuing, deck_count == 0, final_round),
        torch.where(player_rows, torch.zeros_like(passed), passed),
        torch.where(animal_rows, torch.zeros_like(food), food),
        torch.where(animal_rows, torch.zeros_like(light_food), light_food),
        torch.where(animal_rows, torch.zeros_like(predator_used), predator_used),
        torch.where(animal_rows, torch.zeros_like(poisoned), poisoned),
        torch.where(animal_rows, torch.zeros_like(sleeping), sleeping),
        torch.where(continuing, torch.zeros_like(consecutive_passes), consecutive_passes),
        torch.where(continuing, torch.zeros_like(action_done), action_done),
        torch.where(continuing, torch.zeros_like(turn_changed), turn_changed),
        torch.where(continuing, torch.zeros_like(food_supply), food_supply),
    )


def finish_round(food, sleeping, poisoned, traits, owners, animal_mask,
                 pair_first, pair_second, pair_mask, player_count):
    """Return survivor masks, scores and discarded-card counts, all on the input device.

    Shapes are [games, animals], [games, animals, trait slots], and
    [games, pairs]. Padded animal and pair slots are excluded by their masks.
    Pair endpoints index the animal dimension; the first endpoint owns the pair.
    """
    dtype = torch.float32
    present = animal_mask.to(dtype)
    trait_mask = (traits != 0).to(dtype)
    big = (traits == 2).to(dtype)
    parasite = (traits == 4).to(dtype)
    predator = (traits == 18).to(dtype)
    need = 1 + (big.sum(dim=-1) > 0).to(dtype)
    need = need + 2 * (parasite.sum(dim=-1) > 0).to(dtype)
    need = need + (predator.sum(dim=-1) > 0).to(dtype)
    survivors = (animal_mask & (sleeping | (food >= need)) & ~poisoned)
    alive = survivors.to(dtype)
    points = 2 + trait_mask.sum(dim=-1) + big.sum(dim=-1)
    points = points + 2 * parasite.sum(dim=-1) + predator.sum(dim=-1)
    players = torch.arange(player_count, device=food.device, dtype=owners.dtype)
    ownership = (owners.unsqueeze(-1) == players).to(dtype) * present.unsqueeze(-1)
    scores = (ownership * (points * alive).unsqueeze(-1)).sum(dim=1)
    discarded = (ownership * ((1 + trait_mask.sum(dim=-1)) *
                              (present - alive)).unsqueeze(-1)).sum(dim=1)

    animal_indices = torch.arange(food.shape[1], device=food.device, dtype=pair_first.dtype)
    first = (pair_first.unsqueeze(-1) == animal_indices).to(dtype)
    second = (pair_second.unsqueeze(-1) == animal_indices).to(dtype)
    first_alive = torch.bmm(first, alive.unsqueeze(-1)).squeeze(-1)
    second_alive = torch.bmm(second, alive.unsqueeze(-1)).squeeze(-1)
    live_pairs = pair_mask.to(dtype) * first_alive * second_alive
    pair_owner = torch.bmm(first, ownership)
    scores = scores + (pair_owner * live_pairs.unsqueeze(-1)).sum(dim=1)
    discarded = discarded + (pair_owner * (pair_mask.to(dtype) -
                                            live_pairs).unsqueeze(-1)).sum(dim=1)
    return survivors, live_pairs, scores, discarded
