#!/usr/bin/env python3
"""Create results/matr_cohort/endpoint_review.csv and fold_assignment.csv if they are missing.

Usage:
    python code/matr_prepare_cohort.py --root . --matr DATA/MATR
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--matr", required=True, type=Path)
    a = p.parse_args()
    root = a.root.resolve()
    sys.path.insert(0, str(root / "code" / "src"))
    import sensitivity_common as common
    endpoint, folds = common.ensure_primary_artifacts(root, a.matr.resolve())
    print("MATR PREREQUISITES READY")
    print(f"endpoint_review={endpoint}")
    print(f"fold_assignment={folds}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
