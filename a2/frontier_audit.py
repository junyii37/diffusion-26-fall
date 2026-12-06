"""Cross-check the archived labels against independent measurements and peak detection."""

import csv
import gzip
import io
import json
from collections import Counter
from pathlib import Path, PureWindowsPath
from urllib.parse import quote

import numpy as np
from pyabf import ABF
from scipy.signal import find_peaks

from .cross_current_data import MANIFEST, cohort
from .cross_current_score import write_json
from .frontier_compare import metrics, paired
from .frontier_data import DOCS, HASHES, ROOT, SOURCE, source
from .frontier_external import BASE, DIGEST, stimuli


def historical_comparison(root, archive_root):
    cohort(archive_root)
    ids = set(json.loads(MANIFEST.read_text()))
    name = "sweep_inventory.csv"
    data = source(root, name, f"{SOURCE}/{name}", HASHES[name])
    meta = {}
    for r in csv.DictReader(io.StringIO(data.decode())):
        if (
            r["specimen_id"] in ids
            and r["stimulus_name"] == "Long Square"
            and r["stimulus_absolute_amplitude"]
        ):
            a = float(r["stimulus_absolute_amplitude"])
            if a > 0:
                meta[r["specimen_id"], r["sweep_number"]] = a, r["num_spikes"]
    counts = Counter()
    amps = []
    for key in ids:
        rows = json.loads((archive_root / "sources" / (key + ".json")).read_text())["sweeps"]
        for num, r in rows.items():
            observed = r["pyelectro_iclamp_analysis"].get(num + ":max_peak_no")
            if observed is None or (key, num) not in meta:
                continue
            a, v = meta[key, num]
            p = float(r["sweep_metadata"]["aibs_stimulus_amplitude_pa"])
            amps.append(abs(a - p))
            if v:
                counts["explicit_agree" if float(v) == observed else "explicit_disagree"] += 1
            else:
                counts[
                    "missing_recorded_zero" if observed == 0 else "missing_recorded_positive"
                ] += 1
    return {
        "compared": sum(counts.values()),
        "counts": dict(counts),
        "median_amplitude_gap_pa": float(np.median(amps)),
        "max_amplitude_gap_pa": float(np.max(amps)),
    }


def external_comparison(root):
    # This audit runs only after blind forecasts have been finalized.
    stimuli(root)
    data = source(
        root,
        "iSteps-1_thresholded_data.csv",
        BASE + quote("Patch Clamp/1_thresholded_data.csv"),
        DIGEST,
    )
    by_file = {}
    for r in csv.DictReader(io.StringIO(data.decode())):
        name = PureWindowsPath(r["path"]).name
        by_file.setdefault(name, []).append(
            (
                int(r["sweep_number"]),
                float(r["current_injection"]),
                int(float(r["spike_count"])),
                r["recording"].replace("_", ""),
            )
        )
    gaps = []
    raw_counts = {}
    largest = {}
    zero = matches = 0
    for name, rows in by_file.items():
        f = ABF(str(root / "sources" / "isteps" / name))
        for i, (_, amp, observed, key) in enumerate(sorted(rows)):
            if amp <= 0:
                continue
            f.setSweep(i, channel=0)
            on = np.flatnonzero(f.sweepC > amp * 0.5)
            peaks, _ = find_peaks(
                f.sweepY[on[0] : on[-1] + 1],
                height=0,
                prominence=20,
                distance=int(0.001 * f.dataRate),
            )
            gap = len(peaks) - observed
            raw_counts.setdefault((key, amp), []).append(len(peaks))
            if abs(gap) > largest.get("absolute_gap", -1):
                v = f.sweepY[on[0] : on[-1] + 1]
                lower, _ = find_peaks(
                    v, height=-10, prominence=20, distance=int(0.001 * f.dataRate)
                )
                largest = {
                    "record": key,
                    "amp_pA": amp,
                    "absolute_gap": abs(gap),
                    "source_count": observed,
                    "independent_count": len(peaks),
                    "count_with_minus10mV_height": len(lower),
                }
            gaps.append(gap)
            zero += observed == 0
            matches += len(peaks) == observed
    with gzip.open(DOCS / "blind-forecasts.json.gz", "rt") as f:
        public = [r for r in json.load(f) if r["cohort"] == "external"]
    for r in public:
        r["truth"] = [float(np.median(raw_counts[r["record"], a])) for a in r["held_pA"]]
        if r["record"] == largest["record"]:
            largest["role"] = "held" if largest["amp_pA"] in r["held_pA"] else "anchor"
    lock = json.loads((DOCS / "lock.json").read_text())
    c, b = lock["candidate"], lock["control"]
    reranked = metrics(public)
    best = min(reranked, key=lambda k: reranked[k]["mae"])
    return {
        "sweeps": len(gaps),
        "largest_disagreement": largest,
        "held_target_recount": {
            "fixed_input_and_predictions": True,
            "candidate_mae": reranked[c]["mae"],
            "control_mae": reranked[b]["mae"],
            "best": best,
            "best_mae": reranked[best]["mae"],
            "paired": paired(public, c, b),
        },
        "matches": matches,
        "source_zero_sweeps": zero,
        "mae": float(np.mean(np.abs(gaps))),
        "max_abs_gap": int(max(np.abs(gaps))),
        "independent_detector": "Step-window peak >=0 mV, prominence >=20 mV, separation >=1 ms.",
    }


if __name__ == "__main__":
    if not (DOCS / "blind-results.json").exists():
        raise SystemExit("This outcome audit follows blind scoring")
    write_json(
        DOCS / "source-audit.json",
        {
            "previous_allen": historical_comparison(ROOT, Path("runs/cross-current")),
            "isteps_raw": external_comparison(ROOT),
        },
    )
