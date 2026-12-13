"""Batched feeding action masks for the experimental GPU simulator."""

import torch


def feeding_actions(features, traits, owners, animal_mask, pair_first, pair_second,
                    pair_trait, pair_mask, food_supply, action_done, final_round):
    """Produce feed, attack, activate, fat, steal and pass masks for player zero."""
    device = features.device
    dtype = traits.dtype
    count = owners.shape[1]
    animal_id = torch.arange(count, device=device, dtype=owners.dtype)
    own = animal_mask & (owners == 0)
    sleeping = features[:, :, 3] != 0
    fed = features[:, :, 11] != 0
    predator_used = features[:, :, 5] != 0
    pirate_used = features[:, :, 8] != 0
    stomp_used = features[:, :, 9] != 0
    slept = features[:, :, 10] != 0
    food = features[:, :, 0] * 5
    need = features[:, :, 1] * 5
    light = features[:, :, 2] * 5
    stored = features[:, :, 7] * 5
    trait_values = torch.arange(20, device=device, dtype=dtype)
    has = (traits.unsqueeze(-1) == trait_values).any(dim=-2)
    fat_count = (traits == 19).to(dtype).sum(dim=-1)
    start = pair_first.unsqueeze(-1) == animal_id
    end = pair_second.unsqueeze(-1) == animal_id
    symbiosis = pair_mask & (pair_trait == 8)
    first_hungry = (start & (~fed).unsqueeze(1)).any(dim=-1)
    blocked_food = (end & (symbiosis & first_hungry).unsqueeze(-1)).any(dim=1)
    protected = (end & symbiosis.unsqueeze(-1)).any(dim=1)
    receive = (animal_mask & ~sleeping & ~blocked_food &
               (~fed | (fat_count > stored + 0.1)))

    active = ~action_done
    feed = own & receive & active.unsqueeze(-1) & (food_supply > 0).unsqueeze(-1)
    attacker = own & active.unsqueeze(-1) & ~predator_used & has[:, :, 18] & receive
    target = animal_mask & ~protected
    swim = has[:, :, 1]
    attack = (attacker.unsqueeze(-1) & target.unsqueeze(1) &
              (animal_id.view(1, count, 1) != animal_id.view(1, 1, count)) &
              (swim.unsqueeze(-1) == swim.unsqueeze(1)) &
              (~has[:, :, 2].unsqueeze(1) | has[:, :, 2].unsqueeze(-1)) &
              (~has[:, :, 16].unsqueeze(1) | has[:, :, 17].unsqueeze(-1)) &
              (~has[:, :, 15].unsqueeze(1) | ~fed.unsqueeze(1)))
    stomp = own & has[:, :, 12] & ~stomp_used & (food_supply > 0).unsqueeze(-1)
    sleep = own & has[:, :, 13] & ~sleeping & ~slept & ~final_round.unsqueeze(-1)
    activate = torch.stack((stomp, sleep), dim=-1)
    amounts = torch.arange(1, 6, device=device, dtype=dtype)
    fat = (own.unsqueeze(-1) & active.view(-1, 1, 1) & ~sleeping.unsqueeze(-1) &
           (amounts <= stored.unsqueeze(-1) + 0.1) &
           (amounts <= (need - food).unsqueeze(-1) + 0.1))
    pirate = own & has[:, :, 9] & ~pirate_used & receive
    steal_base = (pirate.unsqueeze(-1) & animal_mask.unsqueeze(1) &
                  ~fed.unsqueeze(1) &
                  (animal_id.view(1, count, 1) != animal_id.view(1, 1, count)))
    steal = torch.stack((steal_base & ((food - light) > 0.1).unsqueeze(1),
                         steal_base & (light > 0.1).unsqueeze(1)), dim=-1)
    pass_action = action_done | (food_supply <= 0) | ~(own & receive).any(dim=-1)
    return feed, attack, activate, fat, steal, pass_action
