import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import torch

from simulator_process import add_simulator_arguments, simulator_binary
from train import STRUCTURED_FORMAT, create_policy, games, load_checkpoint


def wilson(wins, games_played):
    z = 1.96
    rate = wins / games_played
    denominator = 1 + z * z / games_played
    center = (rate + z * z / (2 * games_played)) / denominator
    margin = z * math.sqrt(rate * (1 - rate) / games_played +
                           z * z / (4 * games_played * games_played)) / denominator
    return [center - margin, center + margin]


def evaluate_model(path, simulator_dir, games_per_seat):
    model = create_policy_from_checkpoint(path)
    load_checkpoint(model, path)
    seats = {}
    totals = Counter()
    decisions = Counter()
    for baseline in (0, 1):
        counts = Counter()
        for _, rewards, game_counts in games(model, games_per_seat, baseline, simulator_dir, False):
            outcome = rewards[1 - baseline]
            counts[{1: "wins", 0: "ties", -1: "losses"}[outcome]] += 1
            decisions.update(game_counts)
        seats[str(baseline)] = {key: counts[key] for key in ("wins", "ties", "losses")}
        totals.update(counts)
        print(f"{path.name}, baseline seat {baseline}: {seats[str(baseline)]}", flush=True)
    total = sum(totals.values())
    return {
        "model": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "by_baseline_seat": seats,
        "total": {key: totals[key] for key in ("wins", "ties", "losses")},
        "win_rate_wilson_95": wilson(totals["wins"], total),
        "decisions": dict(decisions),
    }


def create_policy_from_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") == STRUCTURED_FORMAT:
        return create_policy("structured")
    return create_policy("mlp")


def main():
    parser = argparse.ArgumentParser(description="Evaluate policies against the current two-player bot")
    add_simulator_arguments(parser)
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--games-per-seat", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.games_per_seat < 1:
        parser.error("games per seat must be positive")
    torch.set_num_threads(1)
    results = {
        "opponent": "existing heuristic bot",
        "games_per_seat": args.games_per_seat,
        "games_are_unpaired": True,
        "simulator_random_seed_controlled": False,
        "simulator_sha256": hashlib.sha256(
            simulator_binary(args.simulator).read_bytes()
        ).hexdigest(),
        "models": [],
    }
    for path in args.models:
        results["models"].append(evaluate_model(path, args.simulator.resolve(), args.games_per_seat))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
