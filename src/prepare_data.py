"""Convert operator Internet KPI series from the original ZIP to validated CSVs."""
import argparse
import hashlib
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_MD5 = "8a3bbc403a99a7c175d3a0703a5ca8fe"
STEP_SECONDS = 300

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    digest = hashlib.md5(args.archive.read_bytes()).hexdigest()
    if digest != EXPECTED_MD5:
        raise ValueError("Archive does not match the documented Zenodo version 1.0 MD5.")

    output = ROOT / "data" / "processed"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    with ZipFile(args.archive) as archive:
        names = archive.namelist()
        metadata = [n for n in names if PurePosixPath(n).name == "data_series_info.txt"]
        if len(metadata) != 1:
            raise ValueError("Expected exactly one data_series_info.txt.")
        kpis = dict(line.split() for line in archive.read(metadata[0]).decode("utf-8").splitlines() if line.strip())
        ids = sorted((sid for sid, kpi in kpis.items() if kpi == "internet"), key=lambda sid: int(sid[1:]))
        if ids != [f"s{i}" for i in range(1, 11)]:
            raise ValueError(f"Unexpected Internet KPI series: {ids}")
        for sid in ids:
            members = [n for n in names if PurePosixPath(n).parent.name == "data_series"
                       and PurePosixPath(n).name == f"{sid}.txt"]
            if len(members) != 1:
                raise ValueError(f"Missing or ambiguous archive file for {sid}.")
            values = np.loadtxt(BytesIO(archive.read(members[0])))
            if values.ndim != 2 or values.shape[1] != 2 or len(values) < 2:
                raise ValueError(f"Expected timestamp and traffic columns for {sid}.")
            timestamps, traffic = values.T
            expected = np.arange(len(values), dtype=np.int64) * STEP_SECONDS
            if not np.isfinite(values).all() or not np.array_equal(timestamps, expected):
                raise ValueError(f"Missing, duplicate, or irregular timestamps for {sid}.")
            if np.any(traffic < 0) or np.any(traffic > 1000):
                raise ValueError(f"Traffic is outside the documented 0–1000 scale: {sid}.")
            csv_name = f"internet_{sid}.csv"
            pd.DataFrame({"step": expected // STEP_SECONDS, "traffic": traffic}).to_csv(output / csv_name, index=False)
            rows.append({"series": sid, "kpi": "internet", "source_member": members[0],
                         "samples": len(traffic), "duration_days": len(traffic) * STEP_SECONDS / 86400,
                         "zero_count": int((traffic == 0).sum()), "min": traffic.min(),
                         "max": traffic.max(), "mean": traffic.mean(), "std": traffic.std(ddof=0),
                         "archive_md5": digest, "csv": csv_name})
    summary = pd.DataFrame(rows)
    summary.to_csv(output / "internet_manifest.csv", index=False)
    print(summary[["series", "samples", "duration_days", "zero_count", "min", "max", "mean"]].round(3).to_string(index=False))
    print(f"Validated and converted {len(rows)} series, {summary['samples'].sum():,} sample values.")
    print("No missing-value imputation, smoothing, normalization, or removal of zero values performed.")

if __name__ == "__main__":
    main()
