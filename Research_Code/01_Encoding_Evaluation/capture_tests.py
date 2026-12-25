#!/usr/bin/env python3
"""Run the verification suite and retain its complete combined transcript."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    environment = dict(os.environ)
    environment["PYTHONPATH"] = "vendor:src"
    environment["MPLCONFIGDIR"] = str(Path(__file__).resolve().parent / ".mplconfig")
    command = [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, env=environment, check=False)
    header = "Command: " + " ".join(command) + "\n\n"
    args.output.resolve().write_text(header + result.stdout, encoding="utf-8")
    print(result.stdout, end="")
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
