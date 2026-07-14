from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


EXCLUDED_PARTS = {
    ".git",
    ".venv",
    "__pycache__",
    "artifacts",
    "data",
    "predictions",
    "reproduced_tables",
    "synthetic_e2e_output",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a content-addressed release manifest")
    parser.add_argument("--source-revision", default="")
    parser.add_argument("--archive-doi", default="")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    output = root / "metadata" / "release_manifest.json"
    files = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path == output:
            continue
        relative = path.relative_to(root)
        if any(part in EXCLUDED_PARTS or part.endswith(".egg-info") for part in relative.parts):
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        files.append({"path": relative.as_posix(), "sha256": digest, "bytes": path.stat().st_size})
    tree_payload = "\n".join(f"{row['path']} {row['sha256']}" for row in files).encode()
    tree_sha256 = hashlib.sha256(tree_payload).hexdigest()
    payload = {
        "release": "PPG-WS",
        "archive_doi": args.archive_doi or None,
        "tree_sha256": tree_sha256,
        "files": files,
    }
    if args.source_revision:
        payload["source_revision"] = args.source_revision
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output} with {len(files)} files")


if __name__ == "__main__":
    main()
