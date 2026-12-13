"""Batched deck dealing for the experimental GPU simulator."""

import torch


def create_deck(player_count, batch_size, device):
    """Create independent shuffled base decks and a card-ID-to-traits catalog."""
    if player_count not in (2, 3, 4) or batch_size < 1:
        raise ValueError("player count must be 2-4 and batch size must be positive")
    counts = ((1, 8, False), (2, 8, True), (3, 8, True), (4, 8, True),
              (5, 4, False), (6, 4, False), (7, 4, False), (8, 4, False),
              (9, 4, False), (10, 4, False), (11, 4, True), (12, 4, True),
              (13, 4, True), (14, 4, True), (15, 4, True), (16, 4, True),
              (17, 4, True))
    divisor = 2 if player_count == 2 else 1
    entries = [(0, 0)]
    for primary, count, double in counts:
        size = count // divisor
        entries.extend((primary, 18 if i < size // 2 else 19) if double else (primary, 0)
                       for i in range(size))
    catalog = torch.tensor(entries, dtype=torch.float32, device=device)
    size = len(entries) - 1
    ids = torch.arange(1, size + 1, dtype=torch.float32, device=device)
    deck = ids.unsqueeze(0).expand(batch_size, -1).clone()
    indices = torch.arange(size, dtype=torch.float32, device=device).unsqueeze(0)
    for index in range(size - 1, 0, -1):
        chosen = torch.randint(index + 1, (batch_size,), device=device).to(deck.dtype)
        first = indices == index
        second = indices == chosen.unsqueeze(-1)
        first_value = (deck * first.to(deck.dtype)).sum(dim=-1, keepdim=True)
        second_value = (deck * second.to(deck.dtype)).sum(dim=-1, keepdim=True)
        deck = torch.where(first, second_value, torch.where(second, first_value, deck))
    return deck, catalog


def deal_initial(deck, player_count):
    """Deal six cards consecutively to each player from the end of each deck."""
    if player_count not in (2, 3, 4) or deck.shape[1] < player_count * 6:
        raise ValueError("deck is too small for the initial deal")
    total = player_count * 6
    hands = deck[:, -total:].flip(dims=(1,)).reshape(deck.shape[0], player_count, 6)
    return hands, torch.full((deck.shape[0],), deck.shape[1] - total,
                             dtype=deck.dtype, device=deck.device)


def deal_after_round(deck, deck_count, hands, hand_mask, survivor_count, first_player):
    """Deal round-robin from the deck's end; return hands, masks, counts and overflow."""
    device = hands.device
    dtype = hands.dtype
    players = hands.shape[1]
    capacity = hands.shape[2]
    player_ids = torch.arange(players, dtype=dtype, device=device)
    hand_ids = torch.arange(capacity, dtype=dtype, device=device)
    deck_ids = torch.arange(deck.shape[1], dtype=dtype, device=device)
    hand_count = hand_mask.to(dtype).sum(dim=-1)
    requested = torch.where((survivor_count == 0) & (hand_count == 0),
                            torch.full_like(survivor_count, 6), survivor_count + 1)
    room = capacity - hand_count
    deliveries = torch.minimum(requested, room)
    offsets = player_ids.unsqueeze(0) - first_player.unsqueeze(-1)
    offsets = torch.where(offsets < 0, offsets + players, offsets)
    earlier = offsets.unsqueeze(1) < offsets.unsqueeze(2)

    cycle = hand_ids.view(1, 1, -1)
    previous_cycles = torch.minimum(deliveries.unsqueeze(-1), cycle).sum(dim=1)
    previous_players = (earlier.unsqueeze(-1) &
                        (deliveries.unsqueeze(1).unsqueeze(-1) > cycle.unsqueeze(1)))
    ranks = previous_cycles.unsqueeze(1) + previous_players.to(dtype).sum(dim=2)
    drawn = (cycle < deliveries.unsqueeze(-1)) & (ranks < deck_count[:, None, None])
    deck_index = deck_count[:, None, None] - 1 - ranks
    selected_cards = (deck[:, None, None, :] *
                      (deck_index.unsqueeze(-1) == deck_ids).to(dtype)).sum(dim=-1)
    targets = hand_count.unsqueeze(-1) + cycle
    placement = (hand_ids.view(1, 1, -1, 1) == targets.unsqueeze(2)) & drawn.unsqueeze(2)
    dealt = (placement.to(dtype) * selected_cards.unsqueeze(2)).sum(dim=-1)
    placed = placement.any(dim=-1)

    blocked_cycle = room.unsqueeze(-1)
    before_cycles = torch.minimum(deliveries.unsqueeze(1), blocked_cycle).sum(dim=-1)
    before_players = (earlier & (deliveries.unsqueeze(1) > blocked_cycle)).to(dtype).sum(dim=-1)
    overflow = ((requested > room) & (before_cycles + before_players < deck_count.unsqueeze(-1))).any(dim=-1)
    remaining = deck_count - drawn.to(dtype).sum(dim=(1, 2))
    return torch.where(placed, dealt, hands), hand_mask | placed, remaining, overflow
