import argparse
import hashlib
import io
import itertools
import json
import math
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import warnings
import zipfile
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Categorical

from simulator_process import add_simulator_arguments, simulator_launch
from structured_policy import FORMAT as STRUCTURED_FORMAT
from structured_policy import StructuredPolicy


FEATURES = 237
FORMAT = "evolution-actions-v3"


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(FEATURES, 64), nn.Tanh(), nn.Linear(64, 1))

    def forward(self, candidates):
        return self.net(candidates).squeeze(-1)


def create_policy(architecture):
    if architecture == "structured":
        return StructuredPolicy()
    return Policy()


def model_state_for_checkpoint(model, inference=None):
    if inference is not None:
        return inference.state_dict()
    return {name: value.detach().cpu() for name, value in model.state_dict().items()}


class Value(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(FEATURES, 64), nn.Tanh(), nn.Linear(64, 1))

    def forward(self, state):
        return self.net(state).squeeze(-1)


class BatchedInference:
    def __init__(self, model, device, max_batch):
        self.model = model
        self.device = device
        self.max_batch = max_batch
        self.requests = queue.Queue()
        self.thread = threading.Thread(target=self._run)
        self.thread.start()

    def __call__(self, candidates):
        future = Future()
        self.requests.put((candidates, future))
        return future.result()

    def _run(self):
        failure = None
        while True:
            request = self.requests.get()
            if request is None:
                return
            batch = [request]
            deadline = time.monotonic() + 0.003
            stopping = False
            while len(batch) < self.max_batch:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    request = self.requests.get(timeout=remaining)
                except queue.Empty:
                    break
                if request is None:
                    stopping = True
                    break
                batch.append(request)
            if failure is None:
                try:
                    context = (torch.no_grad() if torch.device(self.device).type == "privateuseone"
                               else torch.inference_mode())
                    with context:
                        combined = torch.cat([item[0] for item in batch]).to(self.device)
                        scores = self.model(combined).cpu()
                    offset = 0
                    for candidates, future in batch:
                        future.set_result(scores[offset:offset + len(candidates)])
                        offset += len(candidates)
                except Exception as error:
                    failure = error
            if failure is not None:
                for _, future in batch:
                    if not future.done():
                        future.set_exception(failure)
            if stopping:
                return

    def close(self):
        self.requests.put(None)
        self.thread.join()


class BatchedStructuredInference:
    structured = True

    def __init__(self, model, device, max_batch):
        self.model = model
        self.device = device
        self.max_batch = max_batch
        self.requests = queue.Queue()
        self.thread = threading.Thread(target=self._run)
        self.thread.start()

    def __call__(self, example):
        future = Future()
        self.requests.put((example, future))
        return future.result()

    def _run(self):
        failure = None
        while True:
            request = self.requests.get()
            if request is None:
                return
            batch = [request]
            deadline = time.monotonic() + 0.003
            stopping = False
            while len(batch) < self.max_batch:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    request = self.requests.get(timeout=remaining)
                except queue.Empty:
                    break
                if request is None:
                    stopping = True
                    break
                batch.append(request)
            if failure is None:
                try:
                    context = (torch.no_grad() if torch.device(self.device).type == "privateuseone"
                               else torch.inference_mode())
                    with context:
                        logits, _, _ = self.model.score_batch(
                            [item[0] for item in batch], self.device
                        )
                        scores = logits.cpu()
                    for row, (example, future) in enumerate(batch):
                        future.set_result(scores[row, :len(example["actions"])])
                except Exception as error:
                    failure = error
            if failure is not None:
                for _, future in batch:
                    if not future.done():
                        future.set_exception(failure)
            if stopping:
                return

    def close(self):
        self.requests.put(None)
        self.thread.join()


def round_returns(trajectory, round_events, terminal_rewards, weight, win_weight=0.0):
    if (weight > 0 or win_weight > 0) and not round_events:
        raise ValueError("simulator did not report round results")
    player_count = len(terminal_rewards)
    if player_count < 2 or any(len(event[1]) != player_count or len(event[2]) != player_count
                               for event in round_events):
        raise ValueError("round results do not match player count")
    future = [0.0] * player_count
    wins = [0] * player_count
    event_index = len(round_events) - 1
    result = [None] * len(trajectory)
    for index in range(len(trajectory) - 1, -1, -1):
        while event_index >= 0 and round_events[event_index][0] > index:
            scores = round_events[event_index][1]
            total = max(1, sum(scores))
            for player in range(player_count):
                opponents = sum(scores) - scores[player]
                future[player] += (scores[player] - opponents / (player_count - 1)) / total
            winners = round_events[event_index][2]
            if win_weight > 0 and not all(winners):
                for player in range(player_count):
                    wins[player] += winners[player]
            event_index -= 1
        candidates, choice, player, label = trajectory[index]
        feedback = ((weight * future[player] + win_weight * wins[player]) / len(round_events)
                    if round_events else 0.0)
        result[index] = (candidates, choice, player, label, terminal_rewards[player] + feedback)
    return result


def winner_rewards(winners):
    if not winners or not any(winners):
        raise ValueError("game result must contain at least one winner")
    return [0.0] * len(winners) if all(winners) else [
        1.0 if won else -1.0 for won in winners
    ]


def games(policy, count, baseline, simulator_dir, training, teacher=False, round_weight=0.0,
          round_win_weight=0.0, opponent_policy=None, learner=None, player_count=2,
          distill_policy=None):
    if (opponent_policy is None) != (learner is None) or (
            opponent_policy is not None and (baseline != -1 or learner not in (0, 1))):
        raise ValueError("a fixed opponent requires self-play simulator mode and a learner seat")
    flags = []
    if teacher:
        flags.append("EVOLUTION_DEVELOPMENT_TEACHER")
    if training and (round_weight > 0 or round_win_weight > 0):
        flags.append("EVOLUTION_ROUND_RESULTS")
    command, env = simulator_launch(simulator_dir, baseline, count, player_count, flags)
    trajectory = []
    round_events = []
    counts = Counter()
    completed = 0
    diagnostics = tempfile.TemporaryFile()
    process = None
    try:
        process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=diagnostics,
            text=True, encoding="utf-8", bufsize=1, env=env,
        )
        for line in process.stdout:
            message = json.loads(line)
            if message["type"] == "decision":
                player = message["player"]
                options = message["actions"]
                if (player not in range(player_count) or not options or
                        message["phase"] not in ("development", "feeding", "defense") or
                        any(len(option["features"]) != FEATURES for option in options)):
                    raise ValueError("invalid simulator decision")
                is_learner = opponent_policy is None or player == learner
                acting_policy = policy if is_learner else opponent_policy
                if getattr(acting_policy, "structured", False):
                    candidates = {"observation": message["observation"], "actions": options}
                else:
                    candidates = torch.tensor(
                        [option["features"] for option in options], dtype=torch.float32
                    )
                label = message.get("teacher", -1)
                if distill_policy is not None:
                    teacher_candidates = torch.tensor(
                        [option["features"] for option in options], dtype=torch.float32
                    )
                    with torch.inference_mode():
                        label = int(distill_policy(teacher_candidates).argmax().item())
                if teacher and message["phase"] == "development" and (
                        not isinstance(label, int) or label < 0 or label >= len(options)):
                    raise ValueError("invalid or missing development teacher action")
                with torch.no_grad():
                    logits = acting_policy(candidates)
                    decision = (Categorical(logits=logits).sample()
                                if training and is_learner else logits.argmax())
                choice = int(decision.item())
                counts[f"phase:{message['phase']}"] += 1
                counts[f"action:{options[choice]['kind']}"] += 1
                if training and is_learner:
                    trajectory.append((candidates, choice, player, label))
                process.stdin.write(f"{choice}\n")
                process.stdin.flush()
            elif message["type"] == "round_result":
                scores = message["scores"]
                winners = message.get("winners")
                if (not training or (round_weight <= 0 and round_win_weight <= 0) or
                        len(scores) != player_count or
                        any(not isinstance(score, int) or isinstance(score, bool) or score < 0
                            for score in scores) or message["round"] != len(round_events) + 1):
                    raise ValueError("invalid simulator round result")
                if round_win_weight > 0 and (
                        not isinstance(winners, list) or len(winners) != player_count or
                        not all(isinstance(w, bool) for w in winners) or not any(winners) or
                        any(winner and score != max(scores)
                            for winner, score in zip(winners, scores))):
                    raise ValueError("invalid or missing simulator round winners")
                round_events.append((len(trajectory), scores, winners))
                counts["round:feedback"] += 1
            elif message["type"] == "result":
                winners = message["winners"]
                if (len(winners) != player_count or
                        not all(isinstance(w, bool) for w in winners) or not any(winners)):
                    raise ValueError("invalid simulator result")
                rewards = winner_rewards(winners)
                returns = (round_returns(trajectory, round_events, rewards, round_weight, round_win_weight)
                           if training else trajectory)
                yield returns, rewards, counts
                trajectory = []
                round_events = []
                counts = Counter()
                completed += 1
            else:
                raise ValueError("unknown simulator message")
        status = process.wait()
        if status != 0 or completed != count:
            diagnostics.seek(max(0, diagnostics.seek(0, 2) - 4096))
            detail = diagnostics.read().decode("utf-8", errors="replace").strip()
            context = f"{player_count} players, seat argument {baseline}, " + (
                "training" if training else "evaluation"
            )
            raise RuntimeError(f"simulator exited {status} after {completed}/{count} games"
                               f" ({context})" + (f": {detail}" if detail else ""))
    finally:
        diagnostics.close()
        if process is not None:
            if process.poll() is None:
                process.terminate()
                process.wait()
            process.stdin.close()
            process.stdout.close()


def collect_evaluation(policy, count, baseline, simulator_dir, player_count=2):
    outcomes = Counter()
    counts = Counter()
    for _, rewards, game_counts in games(policy, count, baseline, simulator_dir, False,
                                         player_count=player_count):
        outcomes[rewards[baseline if player_count > 2 else 1 - baseline]] += 1
        counts.update(game_counts)
    return outcomes, counts


def evaluate(policy, count, simulator_dir, workers=1, player_count=2):
    outcomes = Counter()
    counts = Counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = []
        for baseline in range(player_count):
            games_at_seat = count // player_count + (count % player_count if baseline == 0 else 0)
            parts = min(max(1, workers // 2), games_at_seat)
            for part in range(parts):
                share = games_at_seat // parts + (part < games_at_seat % parts)
                futures.append(pool.submit(collect_evaluation, policy, share, baseline, simulator_dir,
                                           player_count))
        for future in as_completed(futures):
            worker_outcomes, worker_counts = future.result()
            outcomes.update(worker_outcomes)
            counts.update(worker_counts)
    return outcomes[1], outcomes[0], outcomes[-1], counts


def evaluate_opponent(policy, opponent, count, simulator_dir, workers=1):
    outcomes = Counter()
    def collect(seat, share):
        result = Counter()
        for _, rewards, _ in games(policy, share, -1, simulator_dir, False,
                                   opponent_policy=opponent, learner=seat):
            result[rewards[seat]] += 1
        return result
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = []
        for seat in (0, 1):
            games_at_seat = count // 2 + (count % 2 if seat == 0 else 0)
            parts = min(max(1, workers // 2), games_at_seat)
            for part in range(parts):
                share = games_at_seat // parts + (part < games_at_seat % parts)
                futures.append(pool.submit(collect, seat, share))
        for future in as_completed(futures):
            outcomes.update(future.result())
    return outcomes[1], outcomes[0], outcomes[-1]


def update(model, optimizer, pending, device, imitation_weight, chunk_size=256, critic=None):
    optimizer.zero_grad()
    total_loss = 0.0
    for start in range(0, len(pending), chunk_size):
        chunk = pending[start:start + chunk_size]
        structured = bool(getattr(model, "structured", False))
        if structured:
            examples = [item[0] for item in chunk]
            logits, mask, state = model.score_batch(examples, device)
        else:
            width = max(len(item[0]) for item in chunk)
            observations = torch.zeros((len(chunk), width, FEATURES))
            mask = torch.zeros((len(chunk), width), dtype=torch.bool)
            for row, (candidates, _, _, _) in enumerate(chunk):
                observations[row, :len(candidates)] = torch.as_tensor(
                    candidates, dtype=torch.float32
                )
                mask[row, :len(candidates)] = True
            observations = observations.to(device)
            mask = mask.to(device)
            logits = model(observations)
        actions = torch.tensor([item[1] for item in chunk], dtype=torch.long, device=device)
        rewards = torch.tensor([item[2] for item in chunk], dtype=torch.float32, device=device)
        labels = torch.tensor([item[3] for item in chunk], dtype=torch.long, device=device)
        if logits.device.type == "privateuseone":
            log_probs = torch.log_softmax(logits.masked_fill(~mask, -torch.inf), dim=-1)
            safe_log_probs = log_probs.masked_fill(~mask, 0)
            action_ids = torch.arange(logits.shape[1], device=device).unsqueeze(0)
            action_log_prob = (safe_log_probs * (action_ids == actions.unsqueeze(1)).to(logits.dtype)).sum(dim=1)
            label_log_prob = (safe_log_probs * (action_ids == labels.clamp_min(0).unsqueeze(1)).to(logits.dtype)).sum(dim=1)
            entropy = -(log_probs.exp() * safe_log_probs).sum(dim=1)
        else:
            distribution = Categorical(logits=logits.masked_fill(~mask, -torch.inf))
            action_log_prob = distribution.log_prob(actions)
            label_log_prob = distribution.log_prob(labels.clamp_min(0))
            entropy = distribution.entropy()
        if structured:
            values = model.value_head(state).squeeze(-1)
            advantage = rewards - values.detach()
            value_loss = 0.5 * (values - rewards).square().sum()
        elif critic is not None:
            state = observations.sum(dim=1) / mask.sum(dim=1, keepdim=True)
            values = critic(state)
            advantage = rewards - values.detach()
            value_loss = 0.5 * (values - rewards).square().sum()
        else:
            advantage = rewards
            value_loss = 0.0
        loss = (-(action_log_prob * advantage).sum()
                - 0.01 * entropy.sum()
                - imitation_weight * (
                    label_log_prob * (labels >= 0).to(logits.dtype)
                ).sum() + value_loss) / len(pending)
        loss.backward()
        total_loss += loss.item()
    optimizer.step()
    return total_loss


def load_checkpoint(model, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if bool(getattr(model, "structured", False)):
        if checkpoint.get("format") != STRUCTURED_FORMAT:
            raise ValueError(
                "incompatible checkpoint; the structured graph policy must be trained from scratch"
            )
        model.load_state_dict(checkpoint["state_dict"])
        return checkpoint
    old_dimensions = {"evolution-actions-v1": 177, "evolution-actions-v2": 180}
    old_features = old_dimensions.get(checkpoint.get("format"))
    if old_features is not None and checkpoint.get("features") == old_features:
        state = checkpoint["state_dict"].copy()
        weight = state["net.0.weight"]
        if weight.shape != (64, old_features):
            raise ValueError("invalid old checkpoint dimensions")
        state["net.0.weight"] = torch.cat((weight, torch.zeros((64, FEATURES - old_features))), dim=1)
        print(f"loaded {checkpoint['format']} weights with zero-initialized new features", flush=True)
    elif checkpoint.get("format") == FORMAT and (
            checkpoint.get("features") == FEATURES or
            (checkpoint.get("features") is None and
             checkpoint["state_dict"]["net.0.weight"].shape == (64, FEATURES))):
        state = checkpoint["state_dict"]
    else:
        raise ValueError("incompatible checkpoint; this loader expects an MLP action-policy checkpoint")
    model.load_state_dict(state)
    return checkpoint


def collect_games(policy, count, baseline, simulator_dir, teacher, round_weight, round_win_weight,
                  opponent_policy=None, learner=None, player_count=2, distill_policy=None):
    return list(games(policy, count, baseline, simulator_dir, True, teacher, round_weight,
                      round_win_weight, opponent_policy, learner, player_count, distill_policy))


def collect_batch(policy, count, workers, batch_number, mix_baseline, simulator_dir, teacher,
                  baseline_only=False, round_weight=0.0, round_win_weight=0.0, league=None,
                  player_count=2, distill_policy=None, target_opponent=None):
    workers = min(workers, count)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = []
        for worker in range(workers):
            share = count // workers + (worker < count % workers)
            opponent = None
            learner = None
            kind = None
            if target_opponent is not None:
                baseline = -1
                opponent = target_opponent
                learner = (batch_number + worker) % 2
                kind = "target"
            elif league:
                slot = batch_number * workers + worker
                category = slot % 4
                if category == 0:
                    baseline = (slot // 4) % 2
                    kind = "baseline"
                elif category == 1:
                    baseline = -1
                    kind = "self"
                else:
                    baseline = -1
                    learner = (slot // 4) % 2
                    opponent = league[(slot // 4 + batch_number) % len(league)]
                    kind = "snapshot"
            elif baseline_only:
                baseline = (batch_number * workers + worker) % player_count
            else:
                baseline = (-1, 0, -1, 1)[(batch_number * workers + worker) % 4] if mix_baseline else -1
            futures.append((pool.submit(collect_games, policy, share, baseline, simulator_dir,
                                        teacher, round_weight, round_win_weight, opponent, learner,
                                        player_count, distill_policy),
                            baseline, kind, learner))
        assignments = {future: (baseline, kind, learner) for future, baseline, kind, learner in futures}
        for future in as_completed(assignments):
            for trajectory, rewards, counts in future.result():
                baseline, kind, learner = assignments[future]
                if kind:
                    counts[f"opponent:{kind}"] += 1
                    if learner is not None:
                        counts[f"learner:{learner}"] += 1
                yield trajectory, rewards, counts, baseline


def select_league_paths(paths):
    if len(paths) <= 8:
        return paths
    return [paths[(len(paths) - 1) * index // 7] for index in range(8)]


def gpu_league_opponent(batch_number, paths):
    """Alternate the fixed target with snapshots, preserving whole GPU batches."""
    if not paths:
        raise ValueError("GPU league requires at least one snapshot")
    if batch_number % 2 == 0:
        return None
    return paths[(batch_number // 2) % len(paths)]


def checkpoint_history(output):
    if not output.parent.exists():
        return [], 0
    pattern = re.compile(rf"{re.escape(output.stem)}-epoch-(\d+){re.escape(output.suffix)}")
    numbered = sorted((int(match[1]), path) for path in output.parent.iterdir()
                      if (match := pattern.fullmatch(path.name)) and path.is_file())
    complete = []
    for number, path in numbered:
        if zipfile.is_zipfile(path):
            complete.append((number, path))
        else:
            print(f"ignoring incomplete checkpoint {path}", file=sys.stderr, flush=True)
    return complete, numbered[-1][0] if numbered else 0


def save_checkpoint(checkpoint, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise RuntimeError(f"refusing to overwrite existing checkpoint: {output}")
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=output.name + ".",
                                     suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(checkpoint, temporary)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def optimizer_state_for_checkpoint(optimizer):
    state = optimizer.state_dict()
    state["state"] = {
        key: {name: value.detach().cpu() if torch.is_tensor(value) else value
              for name, value in values.items()}
        for key, values in state["state"].items()
    }
    return state


def main():
    parser = argparse.ArgumentParser(description="Two-player all-phase action-policy experiment")
    add_simulator_arguments(parser, required=False)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--architecture", choices=("mlp", "structured"), default="mlp",
                        help="structured graph policy is a new architecture and trains from scratch")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-run", action="store_true",
                        help="continue an existing checkpoint series; --resume is the initial model")
    parser.add_argument("--games", type=int, default=128)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--evaluate", type=int, default=40)
    parser.add_argument("--device", choices=("xpu", "cpu", "directml"), default="xpu")
    parser.add_argument("--directml-device-name",
                        help="unique DirectML adapter name, required with --device directml")
    parser.add_argument("--seed", type=int, default=42, help="PyTorch seed, not simulator randomness")
    parser.add_argument("--mix-baseline", action="store_true", help="mix self-play and current bot opponents")
    parser.add_argument("--baseline-only", action="store_true", help="train against current bot in both seats")
    parser.add_argument("--actor-critic", action="store_true", help="learn a state-value baseline")
    parser.add_argument("--imitation-weight", type=float, default=0.0, help="development teacher loss weight")
    parser.add_argument("--distill-checkpoint", type=Path,
                        help="MLP checkpoint used to label legal actions for structured-policy distillation")
    parser.add_argument("--distillation-weight", type=float, default=0.0,
                        help="loss weight for decisions selected by --distill-checkpoint")
    parser.add_argument("--round-weight", type=float, default=0.4, help="bounded intermediate round-score weight")
    parser.add_argument("--round-win-weight", type=float, default=0.1, help="bounded round-win bonus weight")
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--workers", type=int, default=1, help="parallel simulator processes")
    parser.add_argument("--update-chunk", type=int, default=256, help="maximum decisions per GPU update chunk")
    parser.add_argument("--gpu-inference", action="store_true", help="batch rollout inference on GPU")
    parser.add_argument("--until-win-rate", type=float, help="continue until confirmed win fraction is reached")
    parser.add_argument("--target-opponent", type=Path,
                        help="train against this frozen MLP instead of the heuristic")
    parser.add_argument("--continuous", action="store_true", help="save each epoch and continue indefinitely")
    parser.add_argument("--confirmation-games", type=int, default=400)
    parser.add_argument("--players", type=int, choices=(2, 3, 4), nargs="+", default=[2],
                        help="one player count, or 2 3 4 for mixed GPU training")
    parser.add_argument("--league-snapshots", type=Path, nargs="+",
                        help="train continuously against saved policies, self-play and current bot")
    args = parser.parse_args()
    player_counts = tuple(args.players)
    if len(player_counts) > 1 and player_counts != (2, 3, 4):
        parser.error("mixed-player training requires --players 2 3 4")
    mixed_players = len(player_counts) > 1
    args.players = player_counts[0]
    if mixed_players and not (args.device == "directml" and args.target_opponent and args.continuous):
        parser.error("mixed-player training requires DirectML, --target-opponent and --continuous")
    if (args.games < 1 or args.batch < 1 or args.evaluate < args.players or
            args.workers < 1 or args.update_chunk < 1):
        parser.error("games and batch must be positive; evaluate must be at least one game per seat")
    if (not math.isfinite(args.imitation_weight) or args.imitation_weight < 0 or
            not math.isfinite(args.distillation_weight) or args.distillation_weight < 0 or
            args.imitation_weight * args.distillation_weight > 0 or
            not math.isfinite(args.learning_rate) or args.learning_rate <= 0 or
            not math.isfinite(args.round_weight) or not math.isfinite(args.round_win_weight) or
            args.round_weight < 0 or args.round_win_weight < 0 or
            args.round_weight + args.round_win_weight > 0.5):
        parser.error("imitation weight must be nonnegative, learning rate positive, and round weights nonnegative with sum at most 0.5")
    if args.until_win_rate is not None and (
            not math.isfinite(args.until_win_rate) or not 0 < args.until_win_rate <= 1 or
            args.confirmation_games < args.players or args.confirmation_games % args.players):
        parser.error("target must be in (0, 1] and confirmation games must be a positive multiple of player count")
    if args.device == "xpu" and not torch.xpu.is_available():
        raise RuntimeError("Intel XPU unavailable; use --device cpu only if appropriate")
    if args.gpu_inference and args.device not in ("xpu", "directml"):
        parser.error("--gpu-inference requires --device xpu or directml")
    if (args.device == "directml") != bool(args.directml_device_name):
        parser.error("--device directml and --directml-device-name must be specified together")
    if args.device == "directml" and args.architecture != "structured":
        parser.error("DirectML support is limited to the structured architecture")
    if args.architecture == "structured" and args.actor_critic:
        parser.error("the structured policy has an integrated value head; omit --actor-critic")
    if args.distill_checkpoint and args.architecture != "structured":
        parser.error("--distill-checkpoint requires --architecture structured")
    if bool(args.distill_checkpoint) != (args.distillation_weight > 0):
        parser.error("--distill-checkpoint and a positive --distillation-weight must be used together")
    if args.baseline_only and args.mix_baseline:
        parser.error("--baseline-only and --mix-baseline are mutually exclusive")
    if (args.players > 2 and not args.baseline_only and
            not (args.target_opponent and args.device == "directml")):
        parser.error("three- and four-player training requires --baseline-only or DirectML with --target-opponent")
    if args.players > 2 and args.until_win_rate is not None:
        parser.error("automatic target handoff is only configured for two-player training")
    if args.continuous and args.until_win_rate is not None:
        parser.error("--continuous and --until-win-rate are mutually exclusive")
    if args.resume_run and not (args.continuous or args.until_win_rate is not None):
        parser.error("--resume-run requires --continuous or --until-win-rate")
    if args.target_opponent and (
            (args.players == 2 and args.until_win_rate is None and not args.continuous) or
            (args.players > 2 and (not args.continuous or args.until_win_rate is not None)) or
            any(args.evaluate < players or args.evaluate % players for players in player_counts) or
            (args.league_snapshots and not (args.device == "directml" and
                                             (args.players == 2 or mixed_players))) or
            args.mix_baseline or
            args.baseline_only):
        parser.error("--target-opponent requires balanced evaluation and either a two-player target or continuous multi-player training")
    if args.league_snapshots and (args.baseline_only or args.mix_baseline or
                                  args.until_win_rate is not None or args.imitation_weight > 0 or
                                  args.distillation_weight > 0):
        parser.error("league training cannot be combined with baseline-only, mix-baseline, "
                     "a win-rate target, or imitation")
    if args.league_snapshots and args.target_opponent and not args.continuous:
        parser.error("GPU league requires continuous training")
    gpu_simulator = args.device == "directml" and args.target_opponent is not None
    if not gpu_simulator and args.simulator is None:
        parser.error("--simulator-dir or --simulator-exe is required without the GPU target simulator")
    if gpu_simulator and (args.imitation_weight > 0 or args.distillation_weight > 0):
        parser.error("the GPU simulator does not support imitation or distillation")
    if gpu_simulator:
        warnings.filterwarnings(
            "error", message=r".*not currently supported on the DML backend and will fall back.*",
            category=UserWarning)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    device = args.device
    if args.device == "directml":
        import torch_directml
        matching = [i for i in range(torch_directml.device_count()) if
                    torch_directml.device_name(i).strip("\0").casefold() ==
                    args.directml_device_name.casefold()]
        if len(matching) != 1:
            raise RuntimeError(f"expected exactly one DirectML adapter named {args.directml_device_name!r}; "
                               f"found {len(matching)}")
        device = torch_directml.device(matching[0])
        print(f"DirectML device: {torch_directml.device_name(matching[0]).strip(chr(0))}", flush=True)
    model = create_policy(args.architecture).to(device)
    checkpoint = None
    history, epoch = checkpoint_history(args.output) if args.resume_run else ([], 0)
    if epoch and not history and args.resume is None:
        raise RuntimeError("no complete checkpoint in the run; provide an initial --resume checkpoint")
    resume = history[-1][1] if history else args.resume
    if resume:
        checkpoint = load_checkpoint(model, resume)
        print(f"resuming from {resume}", flush=True)
    if history:
        saved_players = checkpoint.get("player_counts")
        if (saved_players is None and mixed_players) or (
                saved_players is not None and tuple(saved_players) != player_counts):
            raise ValueError("checkpoint player counts do not match this run")
    distill_policy = None
    if args.distill_checkpoint:
        distill_policy = Policy().cpu()
        load_checkpoint(distill_policy, args.distill_checkpoint)
        distill_policy.eval()
        print(f"distilling action preferences from {args.distill_checkpoint}", flush=True)
    imitation_weight = (args.distillation_weight if args.distill_checkpoint
                        else args.imitation_weight)
    inference = None if gpu_simulator else create_policy(args.architecture).cpu()
    if inference is not None:
        inference.load_state_dict(model.state_dict())
    critic = Value().to(device) if args.actor_critic else None
    if critic is not None and checkpoint and "value_state" in checkpoint:
        critic.load_state_dict(checkpoint["value_state"])
    parameters = itertools.chain(model.parameters(), critic.parameters()) if critic is not None else model.parameters()
    if gpu_simulator:
        from gpu_optimizer import GpuAdam
        optimizer = GpuAdam(parameters, lr=args.learning_rate)
    else:
        optimizer = torch.optim.Adam(parameters, lr=args.learning_rate)
    compatible_optimizer = checkpoint and (("value_state" in checkpoint) == (critic is not None))
    model_format = STRUCTURED_FORMAT if args.architecture == "structured" else FORMAT
    if checkpoint and checkpoint.get("format") == model_format and "optimizer_state" in checkpoint and compatible_optimizer:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        for group in optimizer.param_groups:
            group["lr"] = args.learning_rate
    elif checkpoint and "optimizer_state" in checkpoint:
        print("optimizer architecture changed; starting optimizer state afresh", flush=True)
    pending = []
    simulator_dir = args.simulator.resolve() if args.simulator is not None else None
    target_opponent = None
    opponent_name = "current bot"
    if args.target_opponent:
        weights = args.target_opponent.read_bytes()
        opponent_hash = hashlib.sha256(weights).hexdigest()
        if history and checkpoint.get("target_opponent_sha256") != opponent_hash:
            raise ValueError("the target opponent differs from the one recorded in this run")
        target_opponent = Policy().eval()
        load_checkpoint(target_opponent, io.BytesIO(weights))
        if gpu_simulator:
            from gpu_legacy_features import GpuLegacyPolicy
            target_opponent = GpuLegacyPolicy(target_opponent.to(device))
            print("using batched GPU simulator for training and evaluation", flush=True)
            if args.workers != 1:
                print("GPU simulator batches games on one device; --workers is not used", flush=True)
        opponent_name = args.target_opponent.name
        print(f"frozen opponent: {opponent_name} sha256={opponent_hash}", flush=True)

    def measure(count, players=None):
        players = args.players if players is None else players
        if target_opponent is not None:
            if gpu_simulator:
                from gpu_training import evaluate_target
                return evaluate_target(model, target_opponent, count, args.batch, device, players)
            return (*evaluate_opponent(inference, target_opponent, count, simulator_dir, args.workers), {})
        return evaluate(inference, count, simulator_dir, args.workers, players)

    for players in player_counts:
        before = measure(args.evaluate, players)
        label = f" {players}p" if mixed_players else ""
        print(f"before{label}: {before[0]} wins, {before[1]} ties, {before[2]} losses "
              f"against {opponent_name} in {args.evaluate} games", flush=True)
        if before[3]:
            print(f"before{label} decisions: {dict(before[3])}", flush=True)

    batch_number = (checkpoint.get("batch_number", history[-1][0] * math.ceil(
        checkpoint.get("games", args.games) / args.batch)) if history else 0)
    league_enabled = bool(args.league_snapshots) or mixed_players
    league_seeds = list(args.league_snapshots or ())
    if mixed_players and not league_seeds:
        if history:
            league_seeds = [Path(path) for path in checkpoint.get("league_snapshots", ())]
        elif args.resume:
            league_seeds = [args.resume]
    league_saved = [path for _, path in history] if league_enabled else []
    if args.gpu_inference and not gpu_simulator:
        rollout = (BatchedStructuredInference(model, device, args.workers)
                   if args.architecture == "structured"
                   else BatchedInference(model, device, args.workers))
    else:
        rollout = inference
    try:
        while True:
            epoch += 1
            league_paths = None
            if league_enabled:
                paths = league_seeds + league_saved
                if gpu_simulator:
                    paths = list(dict.fromkeys(path.resolve() for path in paths))
                league_paths = select_league_paths(paths)
            league = None
            if league_paths and not gpu_simulator:
                league = []
                for path in league_paths:
                    opponent = create_policy(args.architecture).cpu()
                    load_checkpoint(opponent, path)
                    opponent.eval()
                    league.append(opponent)
            index = 0
            training_counts = Counter()
            trained_players = set()
            while index < args.games:
                count = min(args.batch, args.games - index)
                if gpu_simulator:
                    from gpu_training import collect_target, update_target
                    players = player_counts[batch_number % len(player_counts)]
                    trained_players.add(players)
                    if mixed_players:
                        print(f"training player count: {players}", flush=True)
                    training_opponent = target_opponent
                    if league_paths:
                        opponent_path = gpu_league_opponent(batch_number, league_paths)
                        if opponent_path is not None:
                            training_opponent = create_policy(args.architecture)
                            load_checkpoint(training_opponent, opponent_path)
                            training_opponent = training_opponent.eval().to(device)
                        selected_name = opponent_path.name if opponent_path else opponent_name
                        training_counts[f"opponent:{selected_name}"] += count
                        print(f"training opponent: {selected_name}", flush=True)
                    seat_offset = batch_number // len(player_counts) if mixed_players else batch_number
                    seats = [(index + seat_offset) % players for index in range(count)]
                    learner_seats = torch.tensor(seats, dtype=torch.long, device=device)
                    decisions, _ = collect_target(
                        model, training_opponent, count, learner_seats, device,
                        args.round_weight, args.round_win_weight, players)
                    pending.extend(decisions)
                    if mixed_players:
                        training_counts[f"players:{players}"] += count
                    training_counts.update(Counter(f"learner:{seat}" for seat in seats))
                    index += count
                    loss = update_target(model, optimizer, pending)
                else:
                    for trajectory, rewards, game_counts, baseline in collect_batch(
                            rollout, count, args.workers, batch_number, args.mix_baseline,
                            simulator_dir, args.imitation_weight > 0, args.baseline_only,
                            args.round_weight, args.round_win_weight, league, args.players,
                            distill_policy, target_opponent):
                        index += 1
                        training_counts.update(game_counts)
                        training_counts[f"games:baseline_{baseline}"] += 1
                        pending.extend((candidates, action, target, label)
                                       for candidates, action, player, label, target in trajectory)
                    if not pending:
                        raise RuntimeError("batch contains no training decisions")
                    loss = update(model, optimizer, pending, device, imitation_weight,
                                  args.update_chunk, critic)
                if not args.gpu_inference and not gpu_simulator:
                    if inference is not None:
                        inference.load_state_dict(model.state_dict())
                pending.clear()
                print(f"epoch {epoch}, trained {index}/{args.games} games; loss={loss:.4f}", flush=True)
                batch_number += 1

            if inference is not None:
                inference.load_state_dict(model.state_dict())
            output = (args.output.with_name(f"{args.output.stem}-epoch-{epoch:03d}{args.output.suffix}")
                      if args.until_win_rate is not None or league or args.continuous else args.output)
            model_state = model_state_for_checkpoint(model, inference)
            saved = {"format": model_format, "features": FEATURES, "state_dict": model_state,
                     "optimizer_state": optimizer_state_for_checkpoint(optimizer), "games": args.games, "epoch": epoch,
                     "batch_number": batch_number,
                     "player_counts": list(player_counts),
                     "round_weight": args.round_weight, "round_win_weight": args.round_win_weight,
                     "actor_critic": args.actor_critic,
                     "distillation_weight": args.distillation_weight}
            if args.distill_checkpoint:
                saved["distill_checkpoint"] = str(args.distill_checkpoint)
            if args.target_opponent:
                saved["target_opponent"] = str(args.target_opponent)
                saved["target_opponent_sha256"] = opponent_hash
            if league_paths:
                saved["league_snapshots"] = [str(path) for path in league_paths]
            if critic is not None:
                saved["value_state"] = critic.state_dict()
            save_checkpoint(saved, output)
            print(f"saved {output}", flush=True)
            print(f"training decisions: {dict(training_counts)}", flush=True)
            for players in (sorted(trained_players) if mixed_players else player_counts):
                after = measure(args.evaluate, players)
                label = f", {players}p" if mixed_players else ""
                print(f"epoch {epoch}{label}: {after[0]} wins, {after[1]} ties, {after[2]} losses "
                      f"against {opponent_name} in {args.evaluate} games", flush=True)
                if after[3]:
                    print(f"evaluation{label} decisions: {dict(after[3])}", flush=True)
            if gpu_simulator and league_enabled:
                league_saved.append(output)
            if league:
                evaluation_opponents = [(league_paths[0], league[0])]
                if len(league_paths) > 1:
                    evaluation_opponents.append((league_paths[-1], league[-1]))
                for path, opponent in evaluation_opponents:
                    result = evaluate_opponent(inference, opponent, args.evaluate, simulator_dir, args.workers)
                    print(f"epoch {epoch}, against {path}: {result[0]} wins, {result[1]} ties, "
                          f"{result[2]} losses in {args.evaluate} games", flush=True)
                league_saved.append(output)
                continue
            if args.until_win_rate is None and not args.continuous:
                break
            if args.continuous:
                continue
            if after[0] / args.evaluate >= args.until_win_rate:
                confirmation = measure(args.confirmation_games)
                print(f"confirmation: {confirmation[0]} wins, {confirmation[1]} ties, "
                      f"{confirmation[2]} losses against {opponent_name} in {args.confirmation_games} games", flush=True)
                if confirmation[0] / args.confirmation_games >= args.until_win_rate:
                    print(f"target achieved: {output}", flush=True)
                    break
    finally:
        if args.gpu_inference and not gpu_simulator:
            rollout.close()


if __name__ == "__main__":
    try:
        main()
    except MemoryError:
        print("training failed: MemoryError (host memory allocation failed)", file=sys.stderr)
        sys.exit(1)
    except UserWarning as error:
        if "not currently supported on the DML backend and will fall back" not in str(error):
            raise
        print(f"training stopped because a GPU operation fell back to CPU: {error}", file=sys.stderr)
        sys.exit(2)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
        print(f"training failed: {error}", file=sys.stderr)
        if (sys.platform == "win32" and isinstance(error, UnicodeDecodeError) and
                b"GetDeviceRemovedReason" in error.object):
            message = error.object.decode("mbcs", errors="backslashreplace")
            print(f"DirectML/DXGI device error: {message}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
