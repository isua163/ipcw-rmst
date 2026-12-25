#!/usr/bin/env python3
"""Write the cell list of the four-batch Tmax analysis, results/matr_tmax_policy/units.csv (Table S44).

The 169 cells are the 124 cells of the main analysis and the 45 eligible cells of the fourth
batch (MATR-CLO), taken from results/matr_cohort/endpoint_review.csv. SHA-256 hashes of the
local raw files are stored with the list so that matr_tmax_policy.py can check that the files
did not change in between. Existing files are not overwritten.

Usage:
    python code/matr_tmax_units.py --root . --matr DATA/MATR
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

EXPECTED = {"MATR-05-12": 41, "MATR-06-30": 43, "MATR-04-12": 40, "MATR-CLO": 45}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--matr", type=Path, required=True)
    a = ap.parse_args()
    root = a.root.resolve()
    out = root / "results" / "matr_tmax_policy"
    units_path = out / "units.csv"
    report_path = out / "units_report.json"
    if units_path.exists() or report_path.exists():
        print(f"exists, left unchanged: {out}")
        return 0

    with open(root / "results" / "matr_cohort" / "endpoint_review.csv", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    truthy = {"true", "1", "yes"}
    units = []
    for r in rows:
        primary = str(r["primary_IR_cohort"]).strip().lower() in truthy
        clo = r["batch_label"] == "MATR-CLO" and str(r["official_eligible"]).strip().lower() in truthy
        if primary or clo:
            units.append({"unit_id": r["unit_id"], "batch": r["batch_label"], "signal": "Tmax",
                          "cohort_role": "primary_124" if primary else "optional_clo_45",
                          "lifetime": int(float(r["author_reconstructed_lifetime"])),
                          "endpoint_source": r["endpoint_source"]})
    counts = {b: sum(u["batch"] == b for u in units) for b in EXPECTED}
    if counts != EXPECTED or len(units) != 169:
        raise RuntimeError(f"expected 169 units {EXPECTED}, got {len(units)} {counts}")

    matr = a.matr.resolve()
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(matr.rglob("*")) if p.is_file() and p.suffix.lower() in {".mat", ".h5", ".hdf5"}}
    if not hashes:
        raise FileNotFoundError(f"no .mat files under {matr}")

    out.mkdir(parents=True, exist_ok=True)
    with open(units_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(units[0]))
        w.writeheader()
        w.writerows(units)
    report_path.write_text(json.dumps({
        "analysis": "cell list of matr_tmax_policy.py",
        "source": "results/matr_cohort/endpoint_review.csv: primary_IR_cohort cells and officially eligible MATR-CLO cells",
        "batch_counts": counts, "n_units": len(units), "raw_file_hashes": hashes,
        "note": "SHA-256 hashes of the local raw files",
    }, indent=2), encoding="utf-8")
    print(f"written: {units_path}")
    print(f"written: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
