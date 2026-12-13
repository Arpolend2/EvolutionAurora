"""GPU match collection and actor-critic updates against a frozen opponent."""

from collections import Counter, defaultdict

import torch

from gpu_game import new_games
from gpu_match import play_games
from gpu_policy_selection import PerGamePolicies
from gpu_rollout import Decision, GpuRollout, POLICY_STATE_FIELDS, decision_loss


def _update_row_limit(decision):
    """Batch compact inputs up to 256 rows without multiplying large action tables."""
    state, limits = decision.state, decision.limits
    animals = (limits.animals if limits else
               state["animal_mask"].shape[1] * state["animal_mask"].shape[2])
    hand = limits.hand if limits else state["hand_mask"].shape[-1]
    pairs = limits.pairs if limits else state["pair_mask"].shape[-1]
    if decision.phase == "development":
        actions = hand * (1 + 6 * animals) + 1
    elif decision.phase == "feeding":
        actions = 3 * animals * animals + 8 * animals + 1
    elif decision.phase == "defense":
        traits = decision.defense_trait_capacity or state["trait_ids"].shape[-1]
        actions = animals + traits + pairs + 2
    else:
        raise ValueError("unknown decision phase")
    # Budget merging against a 64-MiB, 64-wide float action representation.
    return max(1, min(256, 262144 // actions))


def collect_target(model, opponent, count, learner, device, round_weight, round_win_weight,
                   player_count=2):
    """Collect learner decisions against a deterministic opponent on one or both seats."""
    if count < 1 or player_count not in (2, 3, 4):
        raise ValueError("count must be positive and player count must be 2, 3, or 4")
    state, catalog = new_games(player_count, count, device)
    if isinstance(learner, torch.Tensor):
        if learner.shape != (count,) or learner.dtype not in (torch.int32, torch.int64):
            raise ValueError("learner seats must be an integer for each game")
        learner = learner.to(device=device, dtype=torch.long)
        if ((learner < 0) | (learner >= player_count)).any().item():
            raise ValueError("learner seats must be valid for the player count")
        policies = PerGamePolicies(model, opponent, learner)
        sample = True
        recorder = GpuRollout(learner)
    else:
        if (not isinstance(learner, int) or isinstance(learner, bool) or
                not 0 <= learner < player_count):
            raise ValueError("learner seat must be valid for the player count")
        if player_count == 2:
            policies = (model, opponent) if learner == 0 else (opponent, model)
            sample = (learner == 0, learner == 1)
        else:
            policies = PerGamePolicies(
                model, opponent, torch.full((count,), learner, dtype=torch.long, device=device))
            sample = True
        recorder = GpuRollout(learner)
    _, winners = play_games(state, catalog, policies, 20000, sample=sample, recorder=recorder)
    return recorder.returns(winners, round_weight, round_win_weight), winners


def update_target(model, optimizer, decisions):
    """Apply one actor-critic update averaged over all learner decisions."""
    if not decisions:
        raise ValueError("batch contains no training decisions")
    counts = torch.stack([item.mask.to(torch.float32).sum() for item in decisions]).cpu().tolist()
    count = sum(counts)
    if not count:
        raise ValueError("batch contains no training decisions")
    optimizer.zero_grad()
    total = torch.zeros((), dtype=torch.float32, device=decisions[0].mask.device)
    groups = defaultdict(list)
    finite_losses = []
    for decision, active in zip(decisions, counts):
        if active:
            trait_width = decision.state["trait_ids"].shape[-1]
            groups[(decision.phase, decision.limits, trait_width,
                    decision.defense_trait_capacity)].append(decision)

    def update_group(group):
        if len(group) == 1:
            return group[0]
        return Decision(
            {name: torch.cat([item.state[name] for item in group], dim=0)
             for name in POLICY_STATE_FIELDS},
            group[0].phase,
            torch.cat([item.mask for item in group]),
            torch.cat([item.choice for item in group]),
            torch.cat([item.returns for item in group]),
            group[0].limits,
            group[0].defense_trait_capacity)

    for group in groups.values():
        pending = []
        rows = 0
        row_limit = _update_row_limit(group[0])
        for item in group + [None]:
            if pending and (item is None or rows + item.mask.numel() > row_limit):
                decision = update_group(pending)
                loss = decision_loss(model, decision, check_legal=False) / count
                finite_losses.append(torch.isfinite(loss))
                loss.backward()
                total = total + loss.detach()
                pending = []
                rows = 0
            if item is not None:
                pending.append(item)
                rows += item.mask.numel()
    gradients = [torch.isfinite(parameter.grad).all() for parameter in model.parameters()
                 if parameter.grad is not None]
    loss_ok = torch.stack(finite_losses).all() & torch.isfinite(total)
    gradients_ok = torch.stack(gradients).all() if gradients else torch.zeros_like(loss_ok)
    loss_ok, gradients_ok = torch.stack((loss_ok, gradients_ok)).cpu().tolist()
    if not loss_ok:
        raise RuntimeError("nonfinite GPU actor-critic loss")
    if not gradients_ok:
        raise RuntimeError("missing or nonfinite GPU gradients")
    optimizer.step()
    values = [parameter for parameter in model.parameters()]
    values.extend(value for state in optimizer.state.values() for value in state.values()
                  if torch.is_tensor(value) and value.device == total.device)
    finite_state = torch.stack([torch.isfinite(value).all() for value in values]).all()
    state_ok, result = torch.stack((finite_state.to(total.dtype), total)).cpu().tolist()
    if not state_ok:
        raise RuntimeError("nonfinite GPU parameter or optimizer state after update")
    return result


def evaluate_target(model, opponent, count, batch_size, device, player_count=2):
    """Evaluate all learner seats in concurrent batches against frozen opponents."""
    if count < player_count or batch_size < 1 or player_count not in (2, 3, 4):
        raise ValueError("evaluation needs one game per seat and a positive batch size")
    totals = torch.zeros(3, dtype=torch.float32, device=device)
    offset = 0
    while offset < count:
        batch = min(count - offset, batch_size)
        learner = (torch.arange(batch, dtype=torch.long, device=device) + offset) % player_count
        state, catalog = new_games(player_count, batch, device)
        policies = PerGamePolicies(model, opponent, learner)
        _, winners = play_games(state, catalog, policies, 20000)
        learner_won = winners.gather(1, learner.unsqueeze(-1)).squeeze(-1)
        tie = winners.all(dim=-1)
        win = learner_won & ~tie
        loss = ~learner_won & ~tie
        totals = totals + torch.stack(tuple(value.to(totals.dtype).sum()
                                            for value in (win, tie, loss)))
        offset += batch
    result = totals.cpu().tolist()
    return int(result[0]), int(result[1]), int(result[2]), Counter()
