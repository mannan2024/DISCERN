"""Dataset verification, caching, and QA gate execution script.

Usage:
  python datasets/prepare_data.py --data-root /path/to/datasets --datasets levir whu dsifn
"""
from __future__ import annotations

import argparse
import os
import sys

# Ensure root directory is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from datasets.cd_dataset import assert_loader_ok, write_stats
from datasets.whu_prep import build_whu_index

SUPPORTED_DATASETS = ["levir", "dsifn", "whu"]


def main():
    parser = argparse.ArgumentParser(
        description="Verify dataset structures, prepare WHU change cache, and generate stats.json."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=SUPPORTED_DATASETS,
        default=SUPPORTED_DATASETS,
        help="Datasets to verify and prepare.",
    )
    parser.add_argument(
        "--data-root",
        default=os.environ.get("DISCERN_DATA_ROOT", "./data"),
        help="Root directory containing datasets.",
    )
    parser.add_argument(
        "--cache",
        default="./data_cache",
        help="Directory to store cache files and QA outputs.",
    )
    parser.add_argument(
        "--no-qa",
        action="store_true",
        help="Skip WHU alignment and change-ratio QA gates.",
    )
    args = parser.parse_args()

    for ds in args.datasets:
        print(f"\n=== Preparing {ds.upper()} ===")
        try:
            if ds == "whu":
                print("[WHU] Checking and preparing change tile cache...")
                build_whu_index(args.data_root, args.cache, "train", qa=not args.no_qa)
                build_whu_index(args.data_root, args.cache, "test", qa=not args.no_qa)
            assert_loader_ok(ds, args.data_root, args.cache)
        except Exception as e:
            print(f"[Warning] {ds.upper()} preparation encountered: {e}")

    stats_path = write_stats(args.datasets, args.data_root, args.cache)
    print(f"\n[Stats] Generated dataset statistics at: {stats_path}")


if __name__ == "__main__":
    main()
