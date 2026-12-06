"""Verify raw iSteps stimulus metadata and isolate three observed counts per recording."""

import csv
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path, PureWindowsPath
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
from pyabf import ABF
from pyabf.waveform import EpochTable

from .cross_current_data import split
from .frontier_data import Cell, DOCS, ROOT, source

BASE = "https://raw.githubusercontent.com/garrettscarpa/iSteps/3bf3e38637dd38875b5c94b2b5526053b5cd6f17/"
DIGEST = "7ab05f42711a8c2cea0dcc5ffe162711699547dd8c4550ab186978b2cbf2fbf6"


def stimuli(root):
    folder = root / "sources" / "isteps"
    folder.mkdir(parents=True, exist_ok=True)
    commands = {}
    for name, digest in json.loads((DOCS / "isteps-blobs.json").read_text()).items():
        path = folder / Path(name).name
        if path.exists():
            b = path.read_bytes()
        else:
            with urlopen(BASE + quote(name), timeout=45) as resp:
                b = resp.read()
        if hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest() != digest:
            raise ValueError(f"Changed external ABF file: {name}")
        if not path.exists():
            path.write_bytes(b)
        f = ABF(str(path), loadData=False)
        ep = [e for e in EpochTable(f, 0).epochs if e.levelDelta != 0]
        if len(ep) != 1 or f.dacUnits[0] != "pA" or abs(ep[0].duration / f.dataRate - 1) > 0.001:
            raise ValueError(f"Unexpected stimulus in {path.name}")
        commands[path.name] = ep[0].level + np.arange(f.sweepCount) * ep[0].levelDelta
    return commands


def external(root=ROOT, *, anchor_only=True, design_only=False):
    data = source(
        root,
        "iSteps-1_thresholded_data.csv",
        BASE + quote("Patch Clamp/1_thresholded_data.csv"),
        DIGEST,
    )
    proto = stimuli(root)
    recs = defaultdict(lambda: defaultdict(list))
    seen = defaultdict(list)
    for r in csv.DictReader(io.StringIO(data.decode())):
        name = PureWindowsPath(r["path"]).name
        amp = float(r["current_injection"])
        seen[name].append((int(r["sweep_number"]), amp))
        if amp > 0:
            recs[r["recording"]][amp].append(r["spike_count"])
    if set(seen) != set(proto):
        raise ValueError("External raw-to-table file inventory mismatch")
    for name, steps in seen.items():
        np.testing.assert_allclose([a for _, a in sorted(steps)], proto[name], atol=0.01)
    result = []
    for recording, levels in sorted(recs.items()):
        amp = np.array(sorted(levels))
        if len(amp) < 6:
            continue
        y = np.full(len(amp), np.nan)
        if not design_only:
            ix = split(len(amp))[0] if anchor_only else np.arange(len(amp))
            y[ix] = [np.median([float(v) for v in levels[amp[i]]]) for i in ix]
            if np.any(~np.isfinite(y[ix])) or np.any(y[ix] < 0):
                raise ValueError("Invalid explicit sweep count")
        group = recording.rsplit("_", 1)[0]
        result.append(Cell(recording.replace("_", ""), group, "external", amp, y))
    return result


if __name__ == "__main__":
    cells = external(design_only=True)
    print(
        f"Verified {len(cells)} cell designs, {len({c.donor for c in cells})} dates, "
        f"{sum(len(c.held) for c in cells)} held positive amplitudes"
    )
