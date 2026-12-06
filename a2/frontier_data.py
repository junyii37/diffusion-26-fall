"""Build the donor-disjoint three-current benchmark without exposing blind labels."""

import csv
import hashlib
import io
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from .cross_current_data import MANIFEST, OLD, split

SOURCE = "https://raw.githubusercontent.com/Patel-Princy/INCM_project/e035f400a43729528293d37b557682b5aeb0dbc7/data/metadata"
HASHES = {
    "cell_inventory.csv": "40120a1484a992705674cd40779245151dbd84173eb149af289a94d0d553beb9",
    "sweep_inventory.csv": "ce389b7363a2f9eefb709527749a7eb41d5127955296d1e9baae0fca7921cd96",
}
ROOT = Path("runs/frontier")
DOCS = Path("docs/frontier")


def source(root, filename, url, digest):
    folder = root / "sources"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(url, timeout=90) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected upstream revision for {filename}")
    if not path.exists():
        path.write_bytes(data)
    return data


@dataclass
class Cell:
    key: str
    donor: str
    arm: str
    amp: np.ndarray
    counts: np.ndarray

    @property
    def cal(self):
        return split(len(self.amp))[0]

    @property
    def held(self):
        return split(len(self.amp))[1]


def allen(root, arms=("train", "dev"), *, anchor_only=False):
    def table(name):
        data = source(root, name, f"{SOURCE}/{name}", HASHES[name])
        return csv.DictReader(io.StringIO(data.decode()))

    old = set(json.loads(MANIFEST.read_text())) | {str(i) for i in OLD} | {"480353286", "485574832"}
    old |= {r["cell"] for r in json.loads(MANIFEST.with_name("metadata-blobs.json").read_text())}
    donors = {r["specimen_id"]: r["donor_id"] for r in table("cell_inventory.csv")}
    old_donors = {donors[c] for c in old if c in donors}
    sweeps = defaultdict(lambda: defaultdict(list))
    for r in table("sweep_inventory.csv"):
        k = r["specimen_id"]
        if k in old or donors[k] in old_donors or r["stimulus_name"] != "Long Square":
            continue
        if not r["stimulus_duration"] or abs(float(r["stimulus_duration"]) - 1) > 0.02:
            continue
        if r["stimulus_units"] not in {"pA", "Amps"} or not r["stimulus_absolute_amplitude"]:
            continue
        # Both inventory unit tags identify current-clamp sweeps. The numeric
        # absolute-amplitude field is in pA for both, as in the source SDK.
        amp = round(float(r["stimulus_absolute_amplitude"]), 3)
        if amp > 0:
            sweeps[k][amp].append(r["num_spikes"])

    labels = {}
    for k, raw in sweeps.items():
        usable = {a: [s for s in vals if s] for a, vals in raw.items()}
        usable = {a: vals for a, vals in usable.items() if vals}
        if len(usable) >= 6:
            labels[k] = usable
    complete = {k for k, vals in labels.items() if len(vals) == len(sweeps[k])}
    complete_donors = {donors[k] for k in complete}
    result = []
    design = {}
    for key in sorted(labels):
        group = donors[key]
        if key in complete:
            arm = "complete"
        elif group in complete_donors:
            continue
        else:
            fold = int(hashlib.sha256(("frontier-v1/" + group).encode()).hexdigest()[:8], 16) % 10
            arm = "train" if fold <= 6 else "dev" if fold == 7 else "partial-test"
        vals = labels[key]
        amp = np.array(sorted(vals))
        design[key] = dict(
            donor=group, arm=arm, positive_levels=len(sweeps[key]), labelled=len(amp)
        )
        if arm in arms:
            # Never parse responses for a reserved arm during development.
            observed = split(len(amp))[0] if anchor_only else np.arange(len(amp))
            counts = np.full(len(amp), np.nan)
            counts[observed] = [np.median([int(float(s)) for s in vals[amp[i]]]) for i in observed]
            if not np.all(np.isfinite(counts[observed])) or np.any(counts[observed] < 0):
                raise ValueError("Invalid spike count")
            result.append(Cell(key, group, arm, amp, counts))
    return result, design
