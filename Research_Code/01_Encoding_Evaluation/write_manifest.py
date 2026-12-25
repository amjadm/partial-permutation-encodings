#!/usr/bin/env python3
"""Write deterministic SHA-256 manifests for retained artifact directories."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    root = args.directory.resolve()
    manifest = root / "MANIFEST.sha256"
    files = sorted(path for path in root.rglob("*") if path.is_file() and path != manifest)
    lines = [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root)}"
             for path in files]
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(lines)} hashes to {manifest}")


if __name__ == "__main__":
    main()
