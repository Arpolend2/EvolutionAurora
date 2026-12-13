"""GPU-native structured observations for the experimental simulator."""

from typing import NamedTuple

import torch

from gpu_compaction import _pack


class ObservationLimits(NamedTuple):
    animals: int
    hand: int
    pairs: int


def observation_extents(state):
    """Return each row's packed board size and occupied hand and pair prefixes."""
    def prefix(mask):
        indices = torch.arange(1, mask.shape[-1] + 1, dtype=torch.float32, device=mask.device)
        return (mask.to(torch.float32) * indices).flatten(1).amax(dim=-1)

    return (state["animal_mask"].flatten(1).to(torch.float32).sum(dim=-1),
            prefix(state["hand_mask"]), prefix(state["pair_mask"]))


def observation_limits(state, extents):
    """Round occupied dimensions up to reusable GPU tensor shapes."""
    _, players, capacity = state["animal_mask"].shape
    maxima = (players * capacity, state["hand_mask"].shape[-1], state["pair_mask"].shape[-1])

    def bucket(used, available):
        return min(available, 1 << (max(1, int(used)) - 1).bit_length())

    return ObservationLimits(*(bucket(used, available)
                               for used, available in zip(extents, maxima)))


def to_board_index(observed_index, board_map, animal_mask):
    """Translate policy animal indices to board slots, returning -1 if absent."""
    dtype, device = board_map.dtype, board_map.device
    indices = torch.arange(board_map.shape[1], dtype=dtype, device=device)
    selected = (indices == observed_index.to(dtype).unsqueeze(-1)) & animal_mask
    result = (board_map * selected.to(dtype)).sum(dim=-1)
    return torch.where(selected.any(dim=-1), result, torch.full_like(result, -1))


def to_observation_index(board_index, board_map, animal_mask):
    """Translate board slots to policy animal indices, returning -1 if absent."""
    dtype, device = board_map.dtype, board_map.device
    indices = torch.arange(board_map.shape[1], dtype=dtype, device=device)
    selected = (board_map == board_index.to(dtype).unsqueeze(-1)) & animal_mask
    result = (indices * selected.to(dtype)).sum(dim=-1)
    return torch.where(selected.any(dim=-1), result, torch.full_like(result, -1))


def build_observation(state, viewer, return_trait_slots=False, return_board_map=False,
                      limits=None):
    """Build policy inputs, exposing only the viewer's hand.

    All player boards are packed by player and slot. The result is the first
    twelve tensors expected by StructuredPolicy._encode; actions are separate.
    """
    mask = state["animal_mask"]
    batch, players, animal_capacity = mask.shape
    device, dtype = mask.device, torch.float32
    n = players * animal_capacity
    mask_float = mask.to(dtype)
    hand_mask_float = state["hand_mask"].to(dtype)
    discard_mask_float = state["discard_mask"].to(dtype)
    passed_float = state["passed"].to(dtype)
    p = torch.arange(players, dtype=dtype, device=device)
    desired = viewer.to(dtype).unsqueeze(-1) + p
    desired = torch.where(desired >= players, desired - players, desired)
    permutation = (desired.unsqueeze(-1) == p).to(dtype)

    rotated_mask = torch.matmul(permutation, mask_float).reshape(batch, n).bool()
    viewer_selection = permutation[:, :1]
    animals, hand, pairs = limits or ObservationLimits(
        n, state["hand_mask"].shape[-1], state["pair_mask"].shape[-1])
    hand_mask = torch.matmul(
        viewer_selection, hand_mask_float[:, :, :hand]).squeeze(1).bool()
    hand_traits = torch.matmul(
        viewer_selection, state["hand_traits"][:, :, :hand].reshape(batch, players, -1)
    ).reshape(batch, hand, -1).long()
    counts = rotated_mask.to(dtype).sum(dim=-1)
    index = torch.arange(n, dtype=dtype, device=device)
    animal_mask = index[:animals] < counts.unsqueeze(-1)
    original_indices = index.reshape(1, players, animal_capacity).expand(batch, -1, -1)
    rotated_indices = torch.matmul(permutation, original_indices).reshape(batch, 1, n)
    compact_original = _pack(rotated_indices, rotated_mask.unsqueeze(1)).squeeze(1)[:, :animals]
    board_index = compact_original.long()

    def pack(value):
        flat = value.flatten(1, 2)
        if flat.ndim == 2:
            return torch.where(animal_mask, flat.gather(1, board_index), 0)
        trait_index = board_index.unsqueeze(-1).expand(-1, -1, flat.shape[-1])
        return torch.where(animal_mask.unsqueeze(-1), flat.gather(1, trait_index), 0)

    food = pack(state["food"])
    light = pack(state["light_food"])
    sleeping = pack(state["sleeping"])
    poisoned = pack(state["poisoned"])
    predator_used = pack(state["predator_used"])
    trait_ids = pack(state["trait_ids"])
    fat = pack(state["fat_stored"])
    last_round = pack(state["trait_last_round"])
    last_turn = pack(state["trait_last_turn"])
    trait_valid = trait_ids != 0
    trait_vocab = torch.arange(1, 21, dtype=dtype, device=device)
    has_trait = (trait_ids.unsqueeze(-1) == trait_vocab).any(dim=-2)
    animal_traits = has_trait & animal_mask.unsqueeze(-1)
    has_big = has_trait[:, :, 1]
    has_parasite = has_trait[:, :, 3]
    has_predator = has_trait[:, :, 17]
    need = 1 + has_big.to(dtype) + 2 * has_parasite.to(dtype) + has_predator.to(dtype)
    stored = ((trait_ids == 19) & fat).to(dtype).sum(dim=-1)
    recent_traits = torch.stack((
        (trait_ids == 9) & (last_round == state["round"][:, None, None]),
        (trait_ids == 12) & (last_turn == state["feeding_turn"][:, None, None]),
        (trait_ids == 13) & (last_round == (state["round"] - 1)[:, None, None])),
        dim=-1).any(dim=-2)
    pirate_used, stomp_used, slept = recent_traits.unbind(dim=-1)
    animal_mask_float = animal_mask.to(dtype)
    animal_features = torch.stack((food / 5, need / 5, light / 5, sleeping.to(dtype),
                                   poisoned.to(dtype), predator_used.to(dtype),
                                   trait_valid.to(dtype).sum(dim=-1) / 10, stored / 5,
                                   pirate_used.to(dtype), stomp_used.to(dtype), slept.to(dtype),
                                   (sleeping | (food >= need)).to(dtype)), dim=-1)
    animal_features = animal_features * animal_mask_float.unsqueeze(-1)
    animal_traits = animal_traits.to(dtype)

    relative_owner = torch.floor(compact_original / animal_capacity) - viewer.to(dtype).unsqueeze(-1)
    relative_owner = torch.where(relative_owner < 0, relative_owner + players, relative_owner)
    animal_owner = torch.where(animal_mask, relative_owner, 0).long()
    first_match = ((state["pair_first"][:, :pairs].unsqueeze(-1) == compact_original.unsqueeze(1))
                   & animal_mask.unsqueeze(1))
    second_match = ((state["pair_second"][:, :pairs].unsqueeze(-1) == compact_original.unsqueeze(1))
                    & animal_mask.unsqueeze(1))
    edge_mask = state["pair_mask"][:, :pairs] & first_match.any(dim=-1) & second_match.any(dim=-1)
    edge_mask_float = edge_mask.to(dtype)
    edge_first = (first_match.to(dtype) * index[:animals]).sum(dim=-1) * edge_mask_float
    edge_second = (second_match.to(dtype) * index[:animals]).sum(dim=-1) * edge_mask_float
    edge_trait = state["pair_trait"][:, :pairs] * edge_mask_float
    edges = torch.stack((edge_first, edge_second, edge_trait), dim=-1).long()

    player_features = torch.stack((
        state["scores"] / 30,
        hand_mask_float.sum(dim=-1) / 10,
        mask_float.sum(dim=-1) / 10,
        discard_mask_float.sum(dim=-1) / 42,
        passed_float), dim=-1)
    player_features = torch.matmul(permutation, player_features)
    global_features = torch.stack((
        state["round"] / 10, state["food_supply"] / 10, state["final_round"].to(dtype),
        state["action_done"].to(dtype), (state["active_player"] == viewer).to(dtype),
        (state["first_player"] == viewer).to(dtype), state["feeding_turn"] / 20), dim=-1)
    observation = (global_features, state["phase"].long(), player_features,
                   torch.ones(batch, players, dtype=torch.bool, device=device),
                   hand_traits, hand_mask, animal_features, animal_traits, animal_owner,
                   animal_mask, edges, edge_mask)
    if return_board_map:
        return observation, trait_ids, compact_original
    return (observation, trait_ids) if return_trait_slots else observation
