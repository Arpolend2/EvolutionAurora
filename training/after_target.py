import argparse
import re
import subprocess
import sys
from pathlib import Path

from simulator_process import add_simulator_arguments


def confirmed_target(log):
    target = None
    with log.open("rb") as stream:
        bom = stream.read(2)
    encoding = "utf-16" if bom in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    with log.open(encoding=encoding) as stream:
        for line in stream:
            if line.startswith("target achieved: "):
                target = Path(line.removeprefix("target achieved: ").strip())
    if target is None:
        raise RuntimeError("training ended without a confirmed target")
    if not target.is_file():
        raise RuntimeError(f"confirmed checkpoint is missing: {target}")
    return target.resolve()


def previous_snapshots(target):
    match = re.fullmatch(r"(.+)-epoch-(\d+)", target.stem)
    if not match:
        raise ValueError(f"unexpected checkpoint name: {target.name}")
    prefix, final_epoch = match.group(1), int(match.group(2))
    snapshots = []
    for path in target.parent.glob(f"{prefix}-epoch-*{target.suffix}"):
        candidate = re.fullmatch(re.escape(prefix) + r"-epoch-(\d+)", path.stem)
        if candidate and int(candidate.group(1)) <= final_epoch:
            snapshots.append((int(candidate.group(1)), path))
    snapshots.sort()
    if not snapshots or snapshots[-1][1] != target:
        raise RuntimeError("confirmed checkpoint is absent from the snapshot history")
    indices = sorted({0, (len(snapshots) - 1) // 3,
                      (len(snapshots) - 1) * 2 // 3, len(snapshots) - 1})
    return [snapshots[index][1] for index in indices]


def main():
    parser = argparse.ArgumentParser(description="Start continuous league training after a confirmed target")
    parser.add_argument("--process-id", type=int, required=True)
    parser.add_argument("--training-log", type=Path, required=True)
    add_simulator_arguments(parser)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.process_id <= 0:
        parser.error("process ID must be positive")
    print(f"Waiting for training process {args.process_id}", flush=True)
    subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                    f"Wait-Process -Id {args.process_id} -ErrorAction Stop"], check=True)
    target = confirmed_target(args.training_log)
    snapshots = previous_snapshots(target)
    print(f"Confirmed target: {target}", flush=True)
    print("League opponents: " + ", ".join(str(path) for path in snapshots), flush=True)
    simulator_option = "--simulator-exe" if args.simulator.suffix.lower() == ".exe" else "--simulator-dir"
    command = [sys.executable, "-u", str(Path(__file__).with_name("train.py")),
               simulator_option, str(args.simulator), "--output", str(args.output),
               "--resume", str(target), "--device", "xpu", "--gpu-inference",
               "--games", "256", "--batch", "4", "--workers", "1",
               "--update-chunk", "64", "--evaluate", "100", "--actor-critic",
               "--learning-rate", "0.0007", "--continuous", "--league-snapshots"]
    command.extend(str(path) for path in snapshots)
    subprocess.run(command, check=True)
    raise RuntimeError("continuous league training exited unexpectedly")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"automatic league transition failed: {error}", file=sys.stderr, flush=True)
        sys.exit(1)
