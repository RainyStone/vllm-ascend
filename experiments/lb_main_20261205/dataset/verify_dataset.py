#!/usr/bin/env python3
"""Verify rebuilt datasets against DATASET_MANIFEST.json.

Usage: python verify_dataset.py DATA_ROOT DATASET_MANIFEST.json

DATA_ROOT may be either a directory containing one subdirectory per scenario
key (each holding <case_name>.json) or a flat directory of JSON files.
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def find_dataset(root, key, entry):
    name = entry["name"] + ".json"
    for candidate in (root / key / name, root / name):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"{key}: neither {root / key / name} nor {root / name} exists")


def check(root, manifest):
    failures = []
    for key, expected in manifest.items():
        try:
            path = find_dataset(root, key, expected)
        except FileNotFoundError as exc:
            failures.append(f"{key}: {exc}")
            continue
        actual_size = path.stat().st_size
        if actual_size != expected["bytes"]:
            failures.append(f"{key}: size {actual_size} != {expected['bytes']}")
        actual_sha = sha256_file(path)
        if actual_sha != expected["file_sha256"]:
            failures.append(f"{key}: file sha256 {actual_sha} != {expected['file_sha256']}")

        data = json.loads(path.read_text())
        lengths = [len(prompt) for prompt in data["prompts"]]
        checks = {
            "name": (data.get("name"), expected["name"]),
            "pcp": (data.get("pcp"), expected["pcp"]),
            "seed": (data.get("seed"), expected["seed"]),
            "model": (data.get("model"), expected["model"]),
            "shared_long_prefix": (data.get("shared_long_prefix"), expected["shared_long_prefix"]),
            "n_prompts": (len(lengths), expected["n_prompts"]),
            "prompt_sha256": (data.get("prompt_sha256"), expected["prompt_sha256"]),
            "length_hist": (
                {str(k): v for k, v in Counter(lengths).items()},
                expected["length_hist"],
            ),
        }
        plan = data.get("cache_plan", {})
        checks.update(
            {
                "cache_mode": (plan.get("mode"), expected["cache_mode"]),
                "block_size": (plan.get("block_size"), expected["block_size"]),
                "target_ratio": (plan.get("target_ratio"), expected["target_ratio"]),
                "aligned_hit_ratio": (
                    round(plan.get("aligned_hit_ratio", -1), 12),
                    round(expected["aligned_hit_ratio"], 12),
                ),
                "shared_long_indices": (
                    plan.get("shared_long_indices"),
                    expected["shared_long_indices"],
                ),
                "expected_cached_tokens": (
                    plan.get("expected_cached_tokens"),
                    expected["expected_cached_tokens"],
                ),
                "expected_query_tokens": (
                    plan.get("expected_query_tokens"),
                    expected["expected_query_tokens"],
                ),
            }
        )
        for field, (actual, wanted) in checks.items():
            if actual != wanted:
                failures.append(f"{key}: {field} {actual!r} != {wanted!r}")
        if not any(item.startswith(key + ":") for item in failures):
            print(f"OK  {key}  {path}")
    return failures


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    root = Path(sys.argv[1])
    manifest = json.loads(Path(sys.argv[2]).read_text())
    failures = check(root, manifest)
    if failures:
        print("\nFAILED:")
        for failure in failures:
            print("  " + failure)
        raise SystemExit(1)
    print("\nAll datasets match the manifest.")


if __name__ == "__main__":
    main()