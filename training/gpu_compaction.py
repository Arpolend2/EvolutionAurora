"""Stable board and discard compaction after deaths in batched games."""

import torch


def _pack(values, keep):
    """Pack axis 2 within each batch/player, preserving order."""
    return _pack_many((values,), keep)[0]


def _pack_many(values, keep):
    """Pack aligned fields with one shared ordering and gather."""
    dtype = torch.float32
    size = keep.shape[2]
    slots = torch.arange(size, dtype=dtype, device=keep.device)
    priority = torch.where(keep, size - slots, torch.zeros_like(slots))
    indices = torch.topk(priority, size, dim=2, sorted=True).indices
    counts = keep.to(dtype).sum(dim=2, keepdim=True)
    output_mask = slots.view(1, 1, size) < counts
    packed = []
    for original in values:
        flattened = original.reshape(*keep.shape, -1)
        gather_indices = indices.unsqueeze(-1).expand_as(flattened)
        field = torch.gather(flattened, 2, gather_indices)
        field = torch.where(output_mask.unsqueeze(-1), field, torch.zeros_like(field))
        packed.append(field.reshape_as(original))
    return tuple(packed)


def compact_dead(animal_mask, survivors, animal_fields, trait_cards,
                 pair_first, pair_second, pair_mask, pair_fields,
                 discard, discard_mask, pairs_before_animals=True):
    """Compact boards, pairs and discards; rows with overflow are unchanged.

    The first animal field is the animal's card ID and the first pair field is
    its card ID. Pair endpoints use flattened player/animal board indices.
    """
    dtype = torch.float32
    device = animal_mask.device
    batch, players, animals = animal_mask.shape
    pair_capacity = pair_mask.shape[1]
    trait_capacity = trait_cards.shape[-1]
    discard_capacity = discard.shape[-1]
    survivors = survivors & animal_mask
    dead = animal_mask & ~survivors
    original_animal = animal_fields
    old_pair = (pair_first, pair_second, pair_mask) + pair_fields
    index = torch.arange(players * animals, dtype=dtype, device=device)
    player_index = torch.arange(players, dtype=dtype, device=device)
    slot = torch.arange(animals, dtype=dtype, device=device)
    new_slot = survivors.to(dtype).cumsum(dim=-1) - 1
    mapped = (player_index.view(1, players, 1) * animals + new_slot).reshape(batch, -1)
    alive = survivors.reshape(batch, -1)
    first_match = (pair_first.unsqueeze(-1) == index) & alive.unsqueeze(1)
    second_match = (pair_second.unsqueeze(-1) == index) & alive.unsqueeze(1)
    first_alive = first_match.any(dim=-1)
    second_alive = second_match.any(dim=-1)
    pair_live = pair_mask & first_alive & second_alive
    new_first = (first_match.to(dtype) * mapped.unsqueeze(1)).sum(dim=-1)
    new_second = (second_match.to(dtype) * mapped.unsqueeze(1)).sum(dim=-1)
    removed_pairs = pair_mask & ~pair_live

    owner = torch.div(pair_first, animals, rounding_mode="floor")
    pair_owners = owner.unsqueeze(1) == player_index.view(1, players, 1)
    removed_for_player = pair_owners & removed_pairs.unsqueeze(1)
    pair_cards = pair_fields[0].unsqueeze(1).expand(-1, players, -1)
    animal_cards = animal_fields[0].unsqueeze(-1)
    animal_discards = torch.cat((animal_cards, trait_cards), dim=-1).reshape(batch, players, -1)
    dead_cards = torch.cat((dead.unsqueeze(-1),
                            dead.unsqueeze(-1) & (trait_cards != 0)), dim=-1).reshape(batch, players, -1)
    if pairs_before_animals:
        candidates = torch.cat((pair_cards, animal_discards), dim=-1)
        candidate_mask = torch.cat((removed_for_player, dead_cards), dim=-1)
    else:
        candidates = torch.cat((animal_discards, pair_cards), dim=-1)
        candidate_mask = torch.cat((dead_cards, removed_for_player), dim=-1)
    count = discard_mask.to(dtype).sum(dim=-1)
    additions = candidate_mask.to(dtype).sum(dim=-1)
    error = (count + additions > discard_capacity).any(dim=-1)
    d = torch.arange(discard_capacity, dtype=dtype, device=device)
    limit = min(discard_capacity, candidates.shape[-1])
    if limit:
        # Unique descending priorities preserve discard order without a quadratic selector.
        candidate_indices = torch.arange(candidates.shape[-1], dtype=dtype, device=device)
        priority = torch.where(candidate_mask, candidates.shape[-1] - candidate_indices, 0)
        selected_priority = torch.topk(priority, limit, dim=-1, sorted=True).values
        indices = (candidates.shape[-1] - selected_priority).clamp(
            max=candidates.shape[-1] - 1).long()
        # DirectML gather can return incorrect results for these three-dimensional inputs.
        selected_cards = candidates.reshape(batch * players, -1).gather(
            1, indices.reshape(batch * players, -1)).reshape(batch, players, limit)
        offset = d.view(1, 1, -1) - count.unsqueeze(-1)
        positions = offset.clamp(min=0, max=limit - 1).long()
        flat_positions = positions.reshape(batch * players, -1)
        appended = selected_cards.reshape(batch * players, limit).gather(
            1, flat_positions).reshape(batch, players, discard_capacity)
        if appended.dtype != discard.dtype:
            appended = appended.to(discard.dtype)
        occupied = selected_priority.reshape(batch * players, limit).gather(
            1, flat_positions).reshape(batch, players, discard_capacity)
        append_mask = (offset >= 0) & (offset < limit) & (
            occupied > 0)
        new_discard = torch.where(append_mask, appended, discard)
        new_discard_mask = discard_mask | append_mask
    else:
        new_discard, new_discard_mask = discard, discard_mask

    packed_animal = _pack_many(animal_fields, survivors)
    new_animal_mask = slot.view(1, 1, -1) < survivors.to(dtype).sum(dim=-1).unsqueeze(-1)
    pair_keep = pair_live.unsqueeze(1)
    packed_pair = tuple(value.squeeze(1) for value in _pack_many(
        tuple(value.unsqueeze(1) for value in (new_first, new_second) + pair_fields),
        pair_keep))
    pair_slot = torch.arange(pair_capacity, dtype=dtype, device=device)
    packed_pair_mask = pair_slot < pair_live.to(dtype).sum(dim=-1).unsqueeze(-1)

    def restore(new, old):
        return torch.where(error.view(-1, *([1] * (new.ndim - 1))), old, new)

    packed_animal = tuple(restore(new, old) for new, old in zip(packed_animal, original_animal))
    packed_pair_values = packed_pair[:2] + (packed_pair_mask,) + packed_pair[2:]
    packed_pair_values = tuple(restore(new, old) for new, old in zip(packed_pair_values, old_pair))
    return (restore(new_animal_mask, animal_mask), packed_animal, packed_pair_values,
            restore(new_discard, discard), restore(new_discard_mask, discard_mask), error)
