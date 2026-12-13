import argparse
import os
from pathlib import Path


_FLAGS = (
    "EVOLUTION_DEVELOPMENT_TEACHER",
    "EVOLUTION_ROUND_RESULTS",
    "EVOLUTION_TEST_INFORMATION",
    "EVOLUTION_VALIDATE_ACTIONS",
)


def _native_executable(value):
    executable = Path(value).resolve()
    if executable.suffix.lower() != ".exe" or not executable.is_file():
        raise argparse.ArgumentTypeError("expected an existing Windows simulator .exe")
    return executable


def add_simulator_arguments(parser, required=True):
    group = parser.add_mutually_exclusive_group(required=required)
    group.add_argument("--simulator-dir", dest="simulator", type=Path,
                       help="directory containing the Linux simulator for Docker")
    group.add_argument("--simulator-exe", dest="simulator", type=_native_executable,
                       help="native Windows simulator executable (no Docker)")


def simulator_binary(location):
    return location if location.suffix.lower() == ".exe" else location / "evolution-simulator"


def simulator_launch(location, seat, count, players, flags=()):
    args = [str(seat), str(count)]
    if players != 2:
        args.append(str(players))
    if location.suffix.lower() == ".exe":
        if not location.is_file():
            raise FileNotFoundError(f"Native simulator executable is missing: {location}")
        env = os.environ.copy()
        for flag in _FLAGS:
            env.pop(flag, None)
        env.update(dict.fromkeys(flags, "1"))
        return [str(location.resolve()), *args], env
    command = ["docker", "run", "--rm", "-i"]
    for flag in flags:
        command.extend(("-e", f"{flag}=1"))
    command.extend(("-v", f"{location}:/out:ro", "aurora-build-tools:5.2.1.200",
                    "/out/evolution-simulator", *args))
    return command, None
