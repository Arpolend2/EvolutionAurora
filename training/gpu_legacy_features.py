"""GPU encoding for the original 237-feature MLP policy."""

import torch


def _lookup(table, index):
    rows, width = table.shape[1:]
    valid = (index >= 0) & (index < rows)
    offsets = torch.arange(width, dtype=torch.long, device=table.device)
    positions = index.clamp(0, rows - 1).long().unsqueeze(-1) * width + offsets
    selected = table.flatten(1).gather(1, positions.flatten(1)).reshape_as(positions)
    return torch.where(valid.unsqueeze(-1), selected, 0)


def legacy_features(observation, candidates, trait_slots, board_map, animal_capacity):
    (global_features, _, players, player_mask, hand, hand_mask, animal, animal_traits,
     owner, animal_mask, edges, edge_mask) = observation
    kind, trait, card, first, second, values, _ = candidates
    batch, count = kind.shape
    animals, hands = animal_mask.shape[1], hand_mask.shape[1]
    device, dtype = animal.device, animal.dtype
    ids = torch.arange(animals, dtype=dtype, device=device)
    vocab = torch.arange(1, 20, dtype=dtype, device=device)
    owners = owner.to(dtype)
    valid = animal_mask.to(dtype)

    other = torch.ones(batch, dtype=dtype, device=device)
    best_score, best_count = players[:, 1, 0], players[:, 1, 2]
    for player in range(2, players.shape[1]):
        score, animal_count = players[:, player, 0], players[:, player, 2]
        better = player_mask[:, player] & ((score > best_score) |
                 ((score == best_score) & (animal_count > best_count)))
        other = torch.where(better, torch.full_like(other, player), other)
        best_score = torch.where(better, score, best_score)
        best_count = torch.where(better, animal_count, best_count)
    other_player = _lookup(players, other.unsqueeze(-1)).squeeze(1)
    own = players[:, 0]
    global_part = torch.stack((global_features[:, 0], global_features[:, 1],
                               own[:, 1], other_player[:, 1], own[:, 2], other_player[:, 2],
                               own[:, 0], other_player[:, 0], own[:, 3], other_player[:, 3],
                               global_features[:, 2], global_features[:, 3], global_features[:, 4]), dim=-1)
    hand_counts = ((hand.to(dtype).unsqueeze(-1) == vocab) &
                   hand_mask[:, :, None, None]).to(dtype).sum(dim=(1, 2)) / 10
    kind_one_hot = (kind.unsqueeze(-1) == torch.arange(14, device=device)).to(dtype)
    trait_one_hot = (trait.to(dtype).unsqueeze(-1) == vocab).to(dtype)
    selected_card = _lookup(hand.to(dtype), card)
    card_allowed = ((kind == 0) | (kind == 1) | (kind == 2)).to(dtype).unsqueeze(-1)
    primary = (selected_card[:, :, 0].unsqueeze(-1) == vocab).to(dtype) * card_allowed
    secondary = (selected_card[:, :, 1].unsqueeze(-1) == vocab).to(dtype) * card_allowed

    edge_first = edges[:, :, 0].to(dtype).unsqueeze(-1) == ids
    edge_second = edges[:, :, 1].to(dtype).unsqueeze(-1) == ids
    edge_type = edges[:, :, 2].to(dtype)

    def pair_present(which, edge_kind):
        return ((which & (edge_mask & (edge_type == edge_kind)).unsqueeze(-1))
                .any(dim=1).to(dtype))

    connected = edge_first | edge_second
    cooperation = pair_present(connected, 3)
    interaction = pair_present(connected, 11)
    symbiont = pair_present(edge_first, 8)
    protected = pair_present(edge_second, 8)
    individual = torch.stack((
        valid, torch.where(owners == 0, valid, -valid), animal[:, :, 0], animal[:, :, 1],
        animal[:, :, 3], animal[:, :, 4], animal[:, :, 5], animal[:, :, 6], animal[:, :, 2],
        animal[:, :, 7], animal[:, :, 8], animal[:, :, 9], animal[:, :, 10],
        cooperation, interaction, symbiont, protected), dim=-1)
    individual = torch.cat((individual, animal_traits[:, :, :19]), dim=-1)
    individual = individual * valid.unsqueeze(-1)
    local_index = (torch.remainder(board_map, animal_capacity) + 1) * valid / 10
    animal_table = torch.cat((individual, local_index.unsqueeze(-1)), dim=-1)
    first_entry = _lookup(animal_table, first)
    second_entry = _lookup(animal_table, second)
    first_features, first_position = first_entry[..., :-1], first_entry[..., -1]
    second_features, second_position = second_entry[..., :-1], second_entry[..., -1]
    card_position = (card.to(dtype) + 1) * card_allowed.squeeze(-1) / 10

    slot_counts = (trait_slots.unsqueeze(-1) == vocab).to(dtype).sum(dim=2)
    pair_owner = _lookup(owners.unsqueeze(-1), edges[:, :, 0]).squeeze(-1)

    def board(player):
        own_animals = (owners == player.unsqueeze(-1)).to(dtype) * valid
        own_edges = edge_mask & (pair_owner == player.unsqueeze(-1))
        pair_counts = ((edge_type.unsqueeze(-1) == vocab) & own_edges.unsqueeze(-1)).to(dtype).sum(dim=1)
        single_counts = (slot_counts * own_animals.unsqueeze(-1)).sum(dim=1)
        metrics = torch.stack((
            (animal[:, :, 1] * own_animals).sum(dim=1) / 4,
            (animal[:, :, 0] * own_animals).sum(dim=1) / 4,
            ((1 - animal[:, :, 11]) * own_animals).sum(dim=1) / 10,
            (animal[:, :, 11] * own_animals).sum(dim=1) / 10,
            (animal[:, :, 3] * own_animals).sum(dim=1) / 10,
            (animal[:, :, 4] * own_animals).sum(dim=1) / 10,
            (animal_traits[:, :, 17] * (1 - animal[:, :, 5]) * own_animals).sum(dim=1) / 10,
            (animal[:, :, 7] * own_animals).sum(dim=1) / 2,
            ((animal[:, :, 6] * 10 * own_animals).sum(dim=1) + own_edges.to(dtype).sum(dim=1)) / 20,
        ), dim=-1)
        return torch.cat((metrics, (single_counts + pair_counts) / 10), dim=-1)

    own_board = board(torch.zeros(batch, dtype=dtype, device=device))
    other_board = board(other)
    state_features = torch.cat((global_part, hand_counts), dim=-1).unsqueeze(1).expand(-1, count, -1)
    board_features = torch.cat((own_board, other_board, global_features[:, 5:6]), dim=-1)
    board_features = board_features.unsqueeze(1).expand(-1, count, -1)
    action_values = torch.stack((values[:, :, 0], values[:, :, 1], card_position,
                                 first_position, second_position), dim=-1)
    return torch.cat((state_features, kind_one_hot, trait_one_hot, primary, secondary,
                      first_features, second_features, action_values, board_features), dim=-1)


class GpuLegacyPolicy:
    """Adapt the existing MLP model to batched GPU observations."""

    def __init__(self, model):
        self.model = model

    def score_gpu(self, observation, candidates, trait_slots, board_map, animal_capacity):
        features = legacy_features(observation, candidates, trait_slots, board_map, animal_capacity)
        logits = self.model(features)
        if logits.shape != candidates[-1].shape:
            raise ValueError("legacy policy returned an invalid logit shape")
        return logits.masked_fill(~candidates[-1], -torch.inf)
