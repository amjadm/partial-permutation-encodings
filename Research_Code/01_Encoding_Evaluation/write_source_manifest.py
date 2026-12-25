#!/usr/bin/env python3
"""Hash maintained Article 01 source and configuration files."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    files = sorted(
        path for path in root.rglob("*")
        if path.is_file()
        and not any(part in {"vendor", "snapshots", "document_tools", "__pycache__", ".trace_coverage", ".mplconfig"}
                    for part in path.relative_to(root).parts)
        and (path.suffix == ".py" or path.name in {"README.md", "pyproject.toml", "requirements.txt"})
    )
    lines = [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root)}"
             for path in files]
    args.output.resolve().write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(lines)} source hashes")


if __name__ == "__main__":
    main()
