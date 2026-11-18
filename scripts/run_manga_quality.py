#!/usr/bin/env python3
"""Run MaNGA selection and preserve QA tables without rewriting original pipeline."""
import argparse
from pathlib import Path
import sys

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--plateifu", type=str, default=None)
    parser.add_argument("--group", type=str, default="LINER", help="LINER, or ALL")
    parser.add_argument("--arm", choices=["red", "blue"], default="red")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo / "src"))
    from annular_redshift.manga_quality_pipeline import measure_manga_quality_sample

    sample = pd.read_csv(args.sample)
    sample.columns = sample.columns.str.strip().str.lower()
    sample["plateifu"] = sample["plateifu"].astype(str).str.strip()
    if args.plateifu:
        sample = sample[sample["plateifu"] == args.plateifu].copy()
        if len(sample) != 1:
            parser.error("Requested plateifu not uniquely found in sample")
    configs = repo / "configs"
    tables = measure_manga_quality_sample(
        sample, args.data_dir, line_catalog_path=configs / "vacuum_lines.yaml",
        analysis_config_path=configs / "manga_annular.yaml",
        selection_config_path=configs / "manga_selection.yaml", arm=args.arm,
        only_group=None if args.group.upper() == "ALL" else args.group)
    args.out.mkdir(parents=True, exist_ok=True)
    for key, table in zip(("measurements", "pairs", "coverage", "galaxies"), tables):
        out = args.out / f"manga_quality_{args.arm}_{key}.csv"
        table.to_csv(out, index=False)
        print(f"{out} - {len(table)} rows")
    print("Galaxy states:")
    if not tables[3].empty:
        print(tables[3]["galaxy_status"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
