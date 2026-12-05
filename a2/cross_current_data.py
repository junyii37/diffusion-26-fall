"""Pinned Allen long-square count archive; calibration splits depend only on current."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np

REV = "bd54a29bc6e8a6af4ffe109854df78f606ffc282"
BASE = f"https://raw.githubusercontent.com/OpenSourceBrain/AllenInstituteNeuroML/{REV}/CellTypesDatabase/data/bulk_analysis"
MANIFEST = Path(__file__).resolve().parents[1] / "docs/cross-current/source-blobs.json"
OLD = {
    518290966,
    509881736,
    566517779,
    567399060,
    569469018,
    532571720,
    555060623,
    534524026,
    532355382,
    526950199,
}


def fetch(args):
    folder, cell, digest = args
    path = folder / f"{cell}.json"
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(f"{BASE}/{cell}_analysis.json", timeout=45) as response:
            raw = response.read()
    if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != digest:
        raise ValueError(f"Wrong upstream blob for {cell}")
    if not path.exists():
        path.write_bytes(raw)
    data = json.loads(raw)
    if int(data["data_set_id"]) != int(cell):
        raise ValueError("Specimen mismatch")
    counts = {}
    for sweep, row in data["sweeps"].items():
        meta = row["sweep_metadata"]
        current = round(float(meta["aibs_stimulus_amplitude_pa"]), 3)
        if meta["aibs_stimulus_name"] != "Long Square" or current <= 0:
            continue
        count = row["pyelectro_iclamp_analysis"].get(f"{sweep}:max_peak_no")
        if count is not None and np.isfinite(count) and count >= 0:
            counts.setdefault(current, []).append(float(count))
    amps = np.asarray(sorted(counts))
    if len(amps) < 6 or int(cell) in OLD:
        return None
    y = np.asarray([np.median(counts[a]) for a in amps])
    cal, held = split(len(amps))
    dev = cell == "313862167" or int(hashlib.sha256(cell.encode()).hexdigest()[:8], 16) % 3 == 0
    return dict(
        cell=cell, dev=dev, x=amps, y=y, cal=cal, held=held, sweeps=sum(map(len, counts.values()))
    )


def split(n):
    cal = np.array([0, (n - 1) // 2, 3 * (n - 1) // 4])
    return cal, np.setdiff1d(np.arange(n), cal)


def cohort(folder):
    sources = folder / "sources"
    sources.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text())
    with ThreadPoolExecutor(max_workers=6) as pool:
        records = list(pool.map(fetch, [(sources, c, h) for c, h in manifest.items()]))
    return [r for r in records if r is not None]
