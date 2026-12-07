"""Prepare a current-only manifest and exactly three long voltage traces per cell."""

import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
from igor2 import binarywave

RUN = Path("runs/cross-waveform")
DOC = Path("docs/cross-waveform")
REPO = "BlueBrain/SSCxEModelExamples"
REV = "f19bf232a4ae6bd1c7499b2d60cfea932cf8c5c5"
CONFIG = "feature_extraction/feature_extraction_config.json"
ROOT = "feature_extraction/input-traces/"
LONG = ("IV", "IDrest")
SHORT = ("APWaveform", "SpikeRec")
BOUNDS = {
    "IV": (20.0, 1020.0),
    "IDrest": (700.0, 2700.0),
    "APWaveform": (5.0, 55.0),
    "SpikeRec": (10.0, 13.5),
}


def fetch(url):
    for attempt in range(4):
        try:
            with urlopen(url, timeout=35) as response:
                return response.read()
        except HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
        except (URLError, TimeoutError, ConnectionError):
            if attempt == 3:
                raise
        sleep(1 + attempt)


@lru_cache(maxsize=1)
def inventory():
    RUN.mkdir(exist_ok=True, parents=True)
    fp = RUN / "tree.json"
    if not fp.exists():
        fp.write_bytes(
            fetch(f"https://api.github.com/repos/{REPO}/git/trees/{REV}?recursive=1")
        )
    data = json.loads(fp.read_text())
    if data["sha"] != REV or data["truncated"]:
        raise ValueError("incomplete source tree")
    return {r["path"]: r["sha"] for r in data["tree"] if r["type"] == "blob"}


def asset(name):
    path = RUN / "raw" / name
    if path.exists():
        raw = path.read_bytes()
    else:
        raw = fetch(f"https://raw.githubusercontent.com/{REPO}/{REV}/" + quote(name))
    actual = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if inventory()[name] != actual:
        raise ValueError(f"source changed: {name}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(raw)
        tmp.replace(path)
    return raw


def wave(row, channel):
    w = binarywave.load(io.BytesIO(asset(ROOT + row[channel + "_file"])))["wave"]
    hdr = w["wave_header"]
    if not np.isclose(
        float(hdr["hsA"] if "hsA" in hdr else hdr["sfA"][0]),
        row["dt"],
        rtol=1e-5,
        atol=1e-12,
    ):
        raise ValueError(row)
    unit = b"".join(hdr["dataUnits"]).strip(b"\0")
    expected = {"i": b"A", "v": b"V"}[channel]
    if (
        unit not in (b"", expected)
        or row[channel + "_unit"] != expected.decode()
        or row["t_unit"] != "s"
    ):
        raise ValueError((unit, row))
    a = w["wData"].astype(float)
    if a.ndim != 1 or not np.isfinite(a).all():
        raise ValueError(row)
    return a * (1e12 if channel == "i" else 1e3)


def design_row(job):
    fam, r = job
    a = wave(r, "i")
    on, off = BOUNDS[fam]
    dt_ms = r["dt"] * 1000
    onset, offset = round(on / dt_ms), round(off / dt_ms)
    baseline = a[max(0, onset - round(50 / dt_ms)) : onset]
    plateau = a[onset:offset]
    # Trim switching transients and average bins to suppress current-monitor noise.
    trim = max(1, round(len(plateau) * 0.1))
    amp = float(
        np.median([s.mean() for s in np.array_split(plateau[trim:-trim], 7)])
        - np.median([s.mean() for s in np.array_split(baseline, 5)])
    )
    if len(a) < offset + round((4 if fam in SHORT else 0) / dt_ms):
        raise ValueError(f"short trace {fam}: {r}")
    return dict(r, family=fam, amp=amp)


def anchors(rows):
    neg = [r for r in rows if r["amp"] <= -10]
    pos = [r for r in rows if r["amp"] >= 10]
    combos = []
    for a in pos:
        for b in neg:
            for c in pos:
                if c["amp"] <= a["amp"]:
                    continue
                err = max(
                    abs(b["amp"] / a["amp"] + 1), abs(c["amp"] / a["amp"] / 3 - 1)
                )
                combos.append(
                    (err, tuple(int(r["ordinal"]) for r in (a, b, c)), (a, b, c))
                )
    if not combos:
        return (), None
    err, _, triple = min(combos, key=lambda x: x[:2])
    return triple, err


def voltage(row, ljp):
    return wave(row, "v") - ljp


def spikes(v, on, end):
    return int(np.count_nonzero((v[on - 1 : end - 1] < -10) & (v[on:end] >= -10)))


def prepare():
    cfg = json.loads(asset(CONFIG))
    assert all(
        tuple(cfg["options"]["onoff"][k]) == bounds for k, bounds in BOUNDS.items()
    )
    pending = []
    counts = {}
    for cell, rec in sorted(cfg["cells"].items()):
        for fam in (*LONG, *SHORT):
            rows = rec["experiments"].get(fam, {}).get("files", [])
            pending.extend((fam, r) for r in rows)
        counts[cell] = len(pending)
    print("reading current channels", len(pending), flush=True)
    with ThreadPoolExecutor(18) as pool:
        rows = list(pool.map(design_row, pending))
    start = 0
    design = []
    traces = []
    early = []
    omitted = {}
    for cell, end in counts.items():
        group = rows[start:end]
        start = end
        triplet, err = anchors([r for r in group if r["family"] in LONG])
        targets = [r for r in group if r["family"] in SHORT and r["amp"] >= 10]
        if (
            not triplet
            or err > 0.15
            or not any(r["family"] == "APWaveform" for r in targets)
        ):
            omitted[cell] = {"best_relative_error": err, "positive_short": len(targets)}
            continue
        ljp = cfg["cells"][cell]["ljp"]
        assert ljp == 14 and cfg["cells"][cell]["v_corr"] is False
        vs = []
        ys = []
        for r in triplet:
            v = voltage(r, ljp)
            dt = r["dt"] * 1000
            assert np.isclose(dt, 0.25)
            on = round(BOUNDS[r["family"]][0] / dt)
            pre = v[max(0, on - 200) : on]
            vs.append(
                np.r_[
                    np.tile(pre, int(np.ceil(200 / len(pre))))[-200:], v[on : on + 1921]
                ]
            )
            ys.append([spikes(v, on, on + round(d / dt)) for d in (54, 7.5, 480)])
        traces.append(vs)
        early.append(ys)
        design.append(
            {
                "cell": cell,
                "date": cell[1:7],
                "ljp": ljp,
                "relative_error": err,
                "anchors": triplet,
                "targets": targets,
            }
        )
    if not design:
        raise ValueError("no eligible cells")
    DOC.mkdir(parents=True, exist_ok=True)
    (DOC / "design.json").write_text(
        json.dumps({"cells": design, "omitted": omitted}, indent=1) + "\n"
    )
    np.savez_compressed(
        DOC / "observations.npz",
        voltage=np.array(traces, dtype=np.float32),
        counts=np.array(early),
    )
    print("eligible", len(design), "omitted", omitted, flush=True)


if __name__ == "__main__":
    prepare()
