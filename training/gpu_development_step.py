"""Apply validated development actions to a batched GPU state."""

import torch


def apply_development(hands, hand_traits, hand_mask, animal_cards, animal_mask,
                      trait_ids, trait_cards, pair_first, pair_second, pair_traits,
                      pair_cards, pair_mask, active, kind, card, first, second, prop,
                      legal):
    """Apply one action per game; rows reporting errors are left unchanged.

    Cards are positive integer-valued float32 IDs. Boards and trait slots are
    packed within each player. ``first`` and ``second`` address player/slot in
    row-major order. ``legal`` must come from the action-mask generator.
    """
    dtype = hands.dtype
    device = hands.device
    active, kind, card, first, second, prop = (
        value if value.dtype == dtype else value.to(dtype)
        for value in (active, kind, card, first, second, prop)
    )
    batch, players, hand_capacity = hands.shape
    animal_capacity = animal_cards.shape[2]
    trait_capacity = trait_ids.shape[3]
    pair_capacity = pair_cards.shape[1]
    p = torch.arange(players, dtype=dtype, device=device)
    h = torch.arange(hand_capacity, dtype=dtype, device=device)
    a = torch.arange(animal_capacity, dtype=dtype, device=device)
    t = torch.arange(trait_capacity, dtype=dtype, device=device)
    e = torch.arange(pair_capacity, dtype=dtype, device=device)
    selected_player = p.unsqueeze(0) == active.unsqueeze(-1)
    selected_hand = selected_player.unsqueeze(-1) & (h == card.view(batch, 1, 1))
    selected_card = (hands * selected_hand.to(dtype)).sum(dim=(1, 2))
    selected_features = (hand_traits * selected_hand.unsqueeze(-1).to(dtype)).sum(dim=(1, 2))
    selected_trait = (selected_features * (torch.arange(2, dtype=dtype, device=device) ==
                                          prop.unsqueeze(-1)).to(dtype)).sum(dim=1)
    hand_exists = (hand_mask & selected_hand).any(dim=(1, 2))
    animal_count = animal_mask.to(dtype).sum(dim=-1)
    own_count = (animal_count * selected_player.to(dtype)).sum(dim=-1)
    trait_count = (trait_cards != 0).to(dtype).sum(dim=-1)
    flat = p.view(1, players, 1) * animal_capacity + a.view(1, 1, animal_capacity)
    target = flat == first.view(batch, 1, 1)
    target_exists = (target & animal_mask).any(dim=(1, 2))
    target_traits = (trait_count * target.to(dtype)).sum(dim=(1, 2))
    pair_count = pair_mask.to(dtype).sum(dim=-1)
    is_animal = kind == 0
    is_trait = kind == 1
    is_pair = kind == 2
    is_pass = kind == 3
    error = (~legal | ~(is_animal | is_trait | is_pair | is_pass) |
             (~is_pass & ~hand_exists) |
             (is_animal & (own_count >= animal_capacity)) |
             (is_trait & (~target_exists | (target_traits >= trait_capacity))) |
             (is_pair & (pair_count >= pair_capacity)))
    apply = ~error
    play = apply & ~is_pass
    selected_hand = selected_hand & play.view(batch, 1, 1)

    source = h.view(1, 1, hand_capacity) + (
        selected_player.unsqueeze(-1) & play.view(batch, 1, 1) &
        (h.view(1, 1, hand_capacity) >= card.view(batch, 1, 1))).to(dtype)
    permutation = (source.unsqueeze(-1) == h).to(dtype)
    shifted_hands = torch.matmul(permutation, hands.unsqueeze(-1)).squeeze(-1)
    shifted_traits = torch.matmul(permutation, hand_traits)
    new_count = hand_mask.to(dtype).sum(dim=-1) - (selected_player & play.unsqueeze(-1)).to(dtype)
    new_hand_mask = h.view(1, 1, hand_capacity) < new_count.unsqueeze(-1)
    hands = shifted_hands * new_hand_mask.to(dtype)
    hand_traits = shifted_traits * new_hand_mask.unsqueeze(-1).to(dtype)

    new_animal = (selected_player.unsqueeze(-1) &
                  (a == own_count.view(batch, 1, 1)) &
                  (apply & is_animal).view(batch, 1, 1))
    animal_cards = torch.where(new_animal, selected_card.view(batch, 1, 1), animal_cards)
    animal_mask = animal_mask | new_animal
    new_trait = (target.unsqueeze(-1) &
                 (t == target_traits.view(batch, 1, 1, 1)) &
                 (apply & is_trait).view(batch, 1, 1, 1))
    trait_ids = torch.where(new_trait, selected_trait.view(batch, 1, 1, 1), trait_ids)
    trait_cards = torch.where(new_trait, selected_card.view(batch, 1, 1, 1), trait_cards)
    new_pair = ((e == pair_count.unsqueeze(-1)) & (apply & is_pair).unsqueeze(-1))
    pair_first = torch.where(new_pair, first.unsqueeze(-1), pair_first)
    pair_second = torch.where(new_pair, second.unsqueeze(-1), pair_second)
    pair_traits = torch.where(new_pair, selected_trait.unsqueeze(-1), pair_traits)
    pair_cards = torch.where(new_pair, selected_card.unsqueeze(-1), pair_cards)
    pair_mask = pair_mask | new_pair
    return (hands, hand_traits, new_hand_mask, animal_cards, animal_mask, trait_ids,
            trait_cards, pair_first, pair_second, pair_traits, pair_cards, pair_mask, error)
