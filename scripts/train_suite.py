"""Print GRPO commands by default. Pass --execute to train the requested modes."""
import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    modes = json.loads((root / "configs/experiments.json").read_text(encoding="utf-8"))["grpo_modes"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", choices=modes, default=modes)
    parser.add_argument("--execute", action="store_true")
    for flag in ("base", "org", "train", "dev", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    for mode in args.modes:
        command = [sys.executable, "-m", "corepg.training.grpo", "--mode", mode]
        for name in ("base", "train", "dev", "org"):
            if mode != "prg_only" or name != "org":
                command.extend(["--" + name, str(getattr(args, name).resolve())])
        command.extend(["--output", str(args.output.resolve() / mode)])
        print(shlex.join(command), flush=True)
        if args.execute:
            subprocess.run(command, check=True, cwd=root)


if __name__ == "__main__":
    main()
