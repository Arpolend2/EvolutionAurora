"""GPU-native policy candidate encoding for experimental games."""

import torch

from gpu_development_rules import trait_actions_for_hand
from gpu_defense_rules import defense_actions
from gpu_feeding_rules import feeding_actions


def _candidate(shape, kind, trait, card, first_id, second_id, property_id, mask,
               amount=0):
    device = mask.device
    batch = shape[0]

    def expand(value):
        return torch.as_tensor(value, dtype=torch.float32, device=device).expand(shape)

    trait, card, first_id, second_id, property_id, amount = (
        expand(value).reshape(batch, -1)
        for value in (trait, card, first_id, second_id, property_id, amount))
    kinds = torch.full_like(card, kind, dtype=torch.long)
    values = torch.stack((amount, property_id, (card >= 0).to(card.dtype)), dim=-1)
    return (kinds, trait.long(), card.long(), first_id.long(), second_id.long(),
            values, mask.expand(shape).reshape(batch, -1))


def development_policy_actions(observation):
    """Encode all development candidates and their legality on the device.

    Candidate order is fixed and need not match C++ enumeration; legal
    candidates carry the same policy features and action parameters.
    """
    (_, _, _, _, hand, hand_mask, _, animal_traits, owners, animal_mask,
     edges, edge_mask) = observation
    device = hand.device
    batch, hand_count, _ = hand.shape
    animals = animal_mask.shape[1]
    h = torch.arange(hand_count, device=device, dtype=torch.float32)
    a = torch.arange(animals, device=device, dtype=torch.float32)
    prop = torch.arange(2, device=device, dtype=torch.float32)
    trait_vocab = torch.arange(1, 21, device=device, dtype=torch.float32)
    trait_ids = animal_traits.to(torch.float32) * trait_vocab
    trait_mask = trait_actions_for_hand(hand.to(torch.float32), hand_mask, trait_ids,
                                       owners.to(torch.float32), animal_mask)
    own = animal_mask & (owners == 0)
    next_own = (torch.cat((own[:, 1:], torch.zeros_like(own[:, :1])), dim=-1)
                if animals > 1 else torch.zeros_like(own))
    first = a
    second = a + 1
    pair_first = edges[:, :, 0].to(torch.float32).unsqueeze(-1)
    pair_second = edges[:, :, 1].to(torch.float32).unsqueeze(-1)
    connected = ((((pair_first == first) & (pair_second == second)) |
                  ((pair_first == second) & (pair_second == first))) &
                 edge_mask.unsqueeze(-1)).any(dim=1)
    adjacent = own & next_own & ~connected
    pair_type = (hand == 3) | (hand == 8) | (hand == 11)
    pair_legal = hand_mask[:, :, None, None, None] & pair_type[:, :, :, None, None]
    pair_legal = pair_legal & adjacent[:, None, None, :, None]
    direction = prop.view(1, 1, 1, 1, 2)
    pair_legal = pair_legal & ((direction == 0) | (hand[:, :, :, None, None] == 8))

    animal_shape = (batch, hand_count)
    trait_shape = (batch, hand_count, 2, animals)
    pair_shape = (batch, hand_count, 2, animals, 2)
    animal_actions = _candidate(animal_shape, 0, 0, h, -1, -1, 0, hand_mask)
    trait_actions = _candidate(trait_shape, 1, hand[:, :, :, None],
                              h.view(1, -1, 1, 1), a, -1,
                              prop.view(1, 1, 2, 1), trait_mask)
    pair_actions = _candidate(pair_shape, 2, hand[:, :, :, None, None],
                             h.view(1, -1, 1, 1, 1),
                             torch.where(direction == 0, first.view(1, 1, 1, -1, 1),
                                         second.view(1, 1, 1, -1, 1)),
                             torch.where(direction == 0, second.view(1, 1, 1, -1, 1),
                                         first.view(1, 1, 1, -1, 1)),
                             prop.view(1, 1, 2, 1, 1), pair_legal)
    pass_actions = _candidate((batch, 1), 3, 0, -1, -1, -1, 0,
                              torch.ones(batch, 1, dtype=torch.bool, device=device))
    return tuple(torch.cat(parts, dim=1) for parts in zip(
        animal_actions, trait_actions, pair_actions, pass_actions))


def feeding_policy_actions(observation, trait_slots):
    """Encode all feeding candidates and their legality on the device."""
    global_features, _, _, _, _, _, features, _, owners, animal_mask, edges, edge_mask = observation
    batch, animals = animal_mask.shape
    device = animal_mask.device
    indices = torch.arange(animals, dtype=torch.float32, device=device)
    amounts = torch.arange(1, 6, dtype=torch.float32, device=device)
    light = torch.arange(2, dtype=torch.float32, device=device)
    feed, attack, activate, fat, steal, passing = feeding_actions(
        features, trait_slots, owners.to(torch.float32), animal_mask,
        edges[:, :, 0].to(torch.float32), edges[:, :, 1].to(torch.float32),
        edges[:, :, 2].to(torch.float32), edge_mask, global_features[:, 1] * 10,
        global_features[:, 3] != 0, global_features[:, 2] != 0)
    simple = (batch, animals)
    pair = (batch, animals, animals)
    amounts_shape = (batch, animals, 5)
    steal_shape = (batch, animals, animals, 2)
    activation_traits = torch.tensor([12., 13.], device=device)
    entries = (
        _candidate(simple, 4, 0, -1, indices, -1, 0, feed),
        _candidate(pair, 5, 18, -1, indices.view(1, -1, 1), indices, 0, attack),
        _candidate((batch, animals, 2), 6, activation_traits, -1,
                   indices.view(1, -1, 1), -1, 0, activate),
        _candidate(amounts_shape, 7, 19, -1, indices.view(1, -1, 1), -1, 0, fat,
                   amount=amounts / 5),
        _candidate(steal_shape, 8, 9, -1, indices.view(1, -1, 1, 1),
                   indices.view(1, 1, -1, 1), 0, steal, amount=light / 5),
        _candidate((batch, 1), 9, 0, -1, -1, -1, 0, passing.unsqueeze(-1)),
    )
    return tuple(torch.cat(parts, dim=1) for parts in zip(*entries))


def defense_policy_actions(observation, trait_slots, attacker, target, fast_used,
                           redirected, mimic_used):
    """Encode defense candidates and return card/animal selectors for execution."""
    _, _, _, _, _, _, features, _, owners, animal_mask, edges, edge_mask = observation
    batch, animals = animal_mask.shape
    slots, pairs = trait_slots.shape[-1], edge_mask.shape[-1]
    device = animal_mask.device
    attacker = attacker.to(torch.float32)
    target = target.to(torch.float32)
    animal_id = torch.arange(animals, dtype=torch.float32, device=device)
    trait_slot = torch.arange(slots, dtype=torch.float32, device=device)
    pair_slot = torch.arange(pairs, dtype=torch.float32, device=device)
    fast, mimic, tail_traits, tail_pairs, accept = defense_actions(
        trait_slots, owners.to(torch.float32), animal_mask, features[:, :, 11] != 0,
        edges[:, :, 0].to(torch.float32), edges[:, :, 1].to(torch.float32),
        edges[:, :, 2].to(torch.float32), edge_mask, attacker, target,
        fast_used, redirected, mimic_used)
    selected = (animal_id == target.unsqueeze(-1)) & animal_mask
    selected_traits = (trait_slots * selected.unsqueeze(-1).to(trait_slots.dtype)).sum(dim=1)
    target_column, attacker_column = target.unsqueeze(-1), attacker.unsqueeze(-1)
    entries = (
        _candidate((batch, 1), 10, 5, -1, target_column, attacker_column, 0, fast.unsqueeze(-1)),
        _candidate((batch, animals), 11, 6, -1, target_column, animal_id, 0, mimic),
        _candidate((batch, slots), 12, selected_traits, -1, target_column, attacker_column, 0, tail_traits),
        _candidate((batch, pairs), 12, edges[:, :, 2], -1, target_column, attacker_column, 0, tail_pairs),
        _candidate((batch, 1), 13, 0, -1, target_column, attacker_column, 0, accept.unsqueeze(-1)),
    )
    actions = tuple(torch.cat(parts, dim=1) for parts in zip(*entries))
    kinds = torch.cat((torch.zeros(batch, 1, device=device), torch.ones(batch, animals, device=device),
                       torch.full((batch, slots), 2., device=device),
                       torch.full((batch, pairs), 3., device=device),
                       torch.zeros(batch, 1, device=device)), dim=-1)
    indices = torch.cat((torch.full((batch, 1), -1., device=device),
                         animal_id.unsqueeze(0).expand(batch, -1),
                         trait_slot.unsqueeze(0).expand(batch, -1),
                         pair_slot.unsqueeze(0).expand(batch, -1),
                         torch.full((batch, 1), -1., device=device)), dim=-1)
    return actions, (kinds.long(), indices.long())
