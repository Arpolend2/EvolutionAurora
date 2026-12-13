import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


def wait_for_pid(pid):
    from _winapi import (CloseHandle, GetExitCodeProcess, OpenProcess,
                         WAIT_TIMEOUT, WaitForSingleObject)

    try:
        handle = OpenProcess(0x00101000, False, pid)  # SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION
    except OSError as error:
        if error.winerror == 87:  # The process has already exited.
            return None
        raise
    try:
        while WaitForSingleObject(handle, 1000) == WAIT_TIMEOUT:
            pass
        return GetExitCodeProcess(handle)
    finally:
        CloseHandle(handle)


def supervise(command, log, adopt_pid=None):
    def report(message):
        stamp = datetime.now().isoformat(timespec="seconds")
        log.write(f"[{stamp}] supervisor: {message}\n".encode("utf-8"))
        log.flush()

    if adopt_pid is not None:
        report(f"watching existing trainer PID {adopt_pid}")
        status = wait_for_pid(adopt_pid)
        report(f"existing trainer PID {adopt_pid} exited (status {status})")
        if status in (0, 130, 0xC000013A):
            return status

    delay = 15
    while True:
        started = time.monotonic()
        try:
            with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as trainer:
                report(f"started trainer PID {trainer.pid}")
                status = trainer.wait()
        except OSError as error:
            report(f"could not run trainer: {error}")
            status = 1
        report(f"trainer exited (status {status})")
        if status in (0, 2, 130, 0xC000013A):
            return status
        if time.monotonic() - started >= 300:
            delay = 15
        report(f"restarting from the latest checkpoint in {delay}s")
        time.sleep(delay)
        delay = min(delay * 2, 300)


def main():
    parser = argparse.ArgumentParser(description="Restart continuous Evolution training after a failure")
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--adopt-pid", type=int, help="wait for an existing Windows trainer before restarting")
    parser.add_argument("training", nargs=argparse.REMAINDER, help="train.py arguments after --")
    args = parser.parse_args()
    if args.adopt_pid is not None and (sys.platform != "win32" or args.adopt_pid <= 0):
        parser.error("--adopt-pid requires Windows and a positive process ID")
    if args.training[:1] != ["--"] or len(args.training) < 2:
        parser.error("pass train.py arguments after --")
    training = args.training[1:]
    has_target = any(arg.split("=", 1)[0] == "--until-win-rate" for arg in training)
    command = [sys.executable, "-u", str(Path(__file__).with_name("train.py")),
               "--resume-run", *([] if has_target else ["--continuous"]), *training]
    with args.log.open("ab", buffering=0) as log:
        return supervise(command, log, args.adopt_pid)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
