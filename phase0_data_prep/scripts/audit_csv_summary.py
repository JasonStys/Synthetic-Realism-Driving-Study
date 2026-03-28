#!/usr/bin/env python3
"""
Print a one-screen verification summary from ``phase0_data_prep/results/audit_*.csv``
written by ``notebooks/btl_standardization_audit.ipynb``.

Usage (repo root):

  python phase0_data_prep/scripts/audit_csv_summary.py
  python phase0_data_prep/scripts/audit_csv_summary.py --results-dir path/to/results
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


def _read_csv(path: Path) -> tuple[list[str], list[list[str]]]:
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        rows = list(r)
    if not rows:
        return [], []
    return rows[0], rows[1:]


def _print_table(headers: list[str], data: list[list[str]], title: str) -> None:
    print(f"\n{'-' * 72}\n{title}\n{'-' * 72}")
    if not data and not headers:
        print("  (empty)")
        return
    if not data:
        print("  (no data rows)")
        return
    widths = [len(h) for h in headers]
    for row in data:
        for i, cell in enumerate(row):
            if i < len(widths):
                widths[i] = max(widths[i], len(str(cell)))
    def fmt_row(cells: list[str]) -> str:
        parts = []
        for i, c in enumerate(cells):
            w = widths[i] if i < len(widths) else 10
            parts.append(str(c).ljust(w))
        return "  " + "  ".join(parts)

    print(fmt_row(headers))
    print("  " + "-" * (sum(widths) + 2 * (len(headers) - 1)))
    for row in data:
        padded = row + [""] * (len(headers) - len(row))
        print(fmt_row(padded[: len(headers)]))


def main() -> int:
    ap = argparse.ArgumentParser(description="Summarize BTL audit CSVs for quick verification")
    ap.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Directory containing audit_*.csv (default: phase0_data_prep/results next to this script)",
    )
    args = ap.parse_args()

    script_dir = Path(__file__).resolve().parent
    res = args.results_dir
    if res is None:
        res = script_dir.parent / "results"
    res = res.resolve()
    if not res.is_dir():
        print(f"ERROR: results directory not found: {res}", file=sys.stderr)
        return 1

    print(f"Audit CSV summary - {res}")
    audit_files = sorted(res.glob("audit_*.csv"))
    if not audit_files:
        print("  No audit_*.csv files found.", file=sys.stderr)
        return 1

    for path in audit_files:
        headers, data = _read_csv(path)
        if not headers:
            continue
        _print_table(headers, data, path.name)

    print(f"\n{'-' * 72}")
    print("Tip: re-run after `btl_standardization_audit.ipynb` or balance scripts to refresh numbers.")
    return 0


if __name__ == "__main__":
    # Fix variable bug - I used `rows` in _print_table incorrectly
    raise SystemExit(main())
