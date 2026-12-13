"""Batched development action masks for the experimental GPU simulator."""

import torch


def trait_actions_for_hand(hand_traits, hand_mask, animal_traits, animal_owner,
                           animal_mask, active_player=None):
    """Return legal single-animal trait placements."""
    own = animal_mask & ((animal_owner == 0) if active_player is None else
                         (animal_owner == active_player.unsqueeze(-1)))
    card_traits = hand_traits.unsqueeze(-1)
    present = (animal_traits.unsqueeze(1).unsqueeze(1) ==
               card_traits.unsqueeze(-1)).any(dim=-1)
    predator = (animal_traits == 18).any(dim=-1).unsqueeze(1).unsqueeze(1)
    scavenger = (animal_traits == 7).any(dim=-1).unsqueeze(1).unsqueeze(1)
    pair_type = (hand_traits == 3) | (hand_traits == 8) | (hand_traits == 11)
    is_parasite = hand_traits == 4
    card_allowed = hand_mask.unsqueeze(-1) & (hand_traits != 0)
    target_owner = torch.where(is_parasite.unsqueeze(-1),
                               (~own).unsqueeze(1).unsqueeze(1),
                               own.unsqueeze(1).unsqueeze(1))
    conflicting = ((card_traits == 18) & scavenger) | ((card_traits == 7) & predator)
    duplicate = present & (card_traits != 19)
    return (card_allowed.unsqueeze(-1) & ~pair_type.unsqueeze(-1) &
            animal_mask.unsqueeze(1).unsqueeze(1) & target_owner &
            ~conflicting & ~duplicate)


def development_actions(hand_traits, hand_mask, animal_traits, animal_owner,
                        animal_mask, pair_first, pair_second, pair_mask, active_player=None):
    """Produce animal, trait and pair action masks for the active player's hand.

    Animals must be grouped by owner, with each owner's board packed in order.
    Pair endpoint indices refer to that animal dimension. The default observer
    convention uses player zero as the active player.
    """
    device = hand_traits.device
    animals = animal_owner.shape[1]
    indices = torch.arange(animals, device=device, dtype=animal_owner.dtype)
    animal_id = indices.view(1, animals)
    if active_player is None:
        own = animal_mask & (animal_owner == 0)
    else:
        own = animal_mask & (animal_owner == active_player.unsqueeze(-1))
    pair_type = (hand_traits == 3) | (hand_traits == 8) | (hand_traits == 11)
    card_allowed = hand_mask.unsqueeze(-1) & (hand_traits != 0)
    trait_actions = trait_actions_for_hand(hand_traits, hand_mask, animal_traits, animal_owner,
                                          animal_mask, active_player)

    pair_a = pair_first.unsqueeze(-1) == indices
    pair_b = pair_second.unsqueeze(-1) == indices
    existing = ((pair_a.unsqueeze(-1) & pair_b.unsqueeze(-2)) |
                (pair_b.unsqueeze(-1) & pair_a.unsqueeze(-2)))
    existing = (existing & pair_mask.unsqueeze(-1).unsqueeze(-1)).any(dim=1)
    neighbours = animal_id.unsqueeze(-1) + 1 == animal_id.unsqueeze(-2)
    adjacent = (neighbours & own.unsqueeze(-1) & own.unsqueeze(-2) & ~existing)
    reverse = adjacent.transpose(1, 2)
    symbiosis = (hand_traits == 8).unsqueeze(-1).unsqueeze(-1)
    pair_actions = (card_allowed.unsqueeze(-1).unsqueeze(-1) &
                    pair_type.unsqueeze(-1).unsqueeze(-1) &
                    (adjacent.unsqueeze(1).unsqueeze(1) |
                     (symbiosis & reverse.unsqueeze(1).unsqueeze(1))))
    return hand_mask, trait_actions, pair_actions


def state_development_actions(hand_traits, hand_mask, trait_ids, animal_mask,
                              pair_first, pair_second, pair_mask, active_player):
    """Generate masks directly from packed player/animal GPU state tensors."""
    batch, players, _, _ = hand_traits.shape
    animal_capacity = animal_mask.shape[2]
    ids = torch.arange(players, dtype=hand_traits.dtype, device=hand_traits.device)
    select = ids.unsqueeze(0) == active_player.to(hand_traits.dtype).unsqueeze(-1)
    selected_hand = (hand_traits * select.view(batch, players, 1, 1).to(hand_traits.dtype)).sum(dim=1)
    selected_mask = (hand_mask & select.view(batch, players, 1)).any(dim=1)
    owners = ids.view(1, players, 1).expand(batch, players, animal_capacity).reshape(batch, -1)
    return development_actions(selected_hand, selected_mask, trait_ids.flatten(1, 2),
                               owners, animal_mask.flatten(1, 2), pair_first, pair_second,
                               pair_mask, active_player.to(owners.dtype))


def advance_development(hand_count, passed, active_player, first_player):
    """Apply automatic passes and select the next player or the food-roll phase."""
    player_count = hand_count.shape[1]
    passed = passed | (hand_count <= 0)
    finished = passed.all(dim=1)
    ids = torch.arange(player_count, dtype=active_player.dtype, device=active_player.device)
    selected = torch.zeros_like(finished)
    next_player = active_player
    for offset in range(1, player_count + 1):
        candidate = active_player + offset
        candidate = torch.where(candidate >= player_count, candidate - player_count, candidate)
        candidate_ready = (((ids.unsqueeze(0) == candidate.unsqueeze(-1)) & ~passed)
                           .any(dim=1) & ~selected)
        next_player = torch.where(candidate_ready, candidate, next_player)
        selected = selected | candidate_ready
    next_player = torch.where(finished, first_player, next_player)
    return passed, finished, next_player
