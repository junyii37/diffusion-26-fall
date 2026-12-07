"""Build the three-observation capsule, or separately reveal fourth-sweep responses."""

import csv
import io
import itertools
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

import h5py
import numpy as np
from pyabf import ABF

from .frontier_external import BASE, DIGEST, ROOT, source, stimuli

DOC = Path("docs/claim-check")
NWB_URL = "https://raw.githubusercontent.com/BlueBrain/eFEL/1b6c129dd0de1e782ee70777a92d642898af28b5/tests/testdata/JY180308_A_1.nwb"
NWB_NAME = "JY180308_A_1.nwb"


def command_mean(data, rate, lo, hi):
    return (
        np.mean(data[round(lo * rate) : round(hi * rate)], dtype=float)
        * data.attrs["conversion"]
        * 1e12
    )


def designs():
    commands = stimuli(ROOT)
    table = source(
        ROOT,
        "iSteps-1_thresholded_data.csv",
        BASE + quote("Patch Clamp/1_thresholded_data.csv"),
        DIGEST,
    )
    recs = defaultdict(list)
    for r in csv.DictReader(io.StringIO(table.decode())):
        file = Path(r["path"].replace(chr(92), "/")).name
        amp = float(r["current_injection"])
        # The upstream CSV numbers sweeps across both ABF files for a cell.
        local = np.flatnonzero(np.isclose(commands[file], amp, rtol=0, atol=0.01))
        if len(local) != 1:
            raise ValueError((file, amp))
        sweep = int(local[0])
        recs[r["recording"]].append({"file": file, "sweep": sweep, "amp": amp})
    out = []
    for name, rows in sorted(recs.items()):
        anchors = []
        for amp in [100, -100, 300]:
            selected = [r for r in rows if r["amp"] == amp]
            if len(selected) != 1:
                raise ValueError((name, amp, len(selected)))
            anchors.extend(selected)
        targets = sorted(
            [r for r in rows if r["amp"] > 0 and r not in anchors],
            key=lambda r: r["amp"],
        )
        assert len({r["amp"] for r in targets}) == len(targets)
        out.append(
            {
                "name": name,
                "group": name.rsplit("_", 1)[0],
                "source": "iSteps",
                "anchors": anchors,
                "targets": targets,
            }
        )
    with h5py.File(nwb()) as h:
        rows = []
        for k, g in h["stimulus/presentation"].items():
            _, family, sweep = k.split("__")
            if int(sweep) >= 130 or family not in ("IV", "IDRest"):
                continue
            a = g["data"]
            rate = float(g["starting_time"].attrs["rate"])

            amp = command_mean(a, rate, 0.28, 0.70) - command_mean(a, rate, 0.10, 0.24)
            if abs(amp) > 1:
                rows.append({"file": NWB_NAME, "sweep": k, "amp": float(amp)})
        pos = [r for r in rows if r["amp"] > 0]
        neg = [r for r in rows if r["amp"] < 0]
        combos = [
            (
                max(
                    abs(-n["amp"] / p["amp"] - 1), abs(high["amp"] / (3 * p["amp"]) - 1)
                ),
                p,
                n,
                high,
            )
            for p, n, high in itertools.product(pos, neg, pos)
            if high["amp"] > p["amp"]
        ]
        err, p, n, high = min(combos, key=lambda c: (c[0], -c[1]["amp"]))
        if err > 0.08:
            raise ValueError("Independent cell lacks matched current sweep triplet")
        targets = sorted(
            [
                r
                for r in pos
                if min(abs(r["amp"] / p["amp"] - 1), abs(r["amp"] / high["amp"] - 1))
                >= 0.08
            ],
            key=lambda r: r["amp"],
        )
        out.append(
            {
                "name": NWB_NAME[:-4],
                "group": "eFEL",
                "source": "eFEL",
                "anchors": [p, n, high],
                "targets": targets,
            }
        )
    return out


def nwb():
    from hashlib import sha1
    from urllib.request import urlopen

    path = Path("runs/claim-check/external") / NWB_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urlopen(NWB_URL, timeout=90) as resp:
            path.write_bytes(resp.read())
    data = path.read_bytes()
    if (
        sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        != "5315045fc3b97642890c69cafeaf6726d0c45454"
    ):
        raise ValueError("eFEL source checksum")
    return path


@lru_cache(maxsize=2)
def abf(file):
    return ABF(str(ROOT / "sources" / "isteps" / file))


def read_sweep(r):
    if r["file"] == NWB_NAME:
        with h5py.File(nwb_path()) as h:
            g = h["acquisition"][r["sweep"].replace("ics__", "ic__", 1)]
            a = g["data"]
            assert a.attrs["unit"] == "volts"
            rate = float(g["starting_time"].attrs["rate"])
            v = (
                a[...].astype(float) * a.attrs["conversion"] + a.attrs.get("offset", 0)
            ) * 1000
        on = round(0.25 * rate)
    else:
        f = abf(r["file"])
        f.setSweep(r["sweep"], channel=0)
        assert f.sweepUnitsY == "mV" and f.sweepUnitsC == "pA"
        rate = f.dataRate
        on = f.sweepEpochs.p1s[2]
        np.testing.assert_allclose(f.sweepC[on + 5], r["amp"], atol=0.01)
        assert (f.sweepEpochs.p2s[2] - on) / rate >= 0.48
        v = f.sweepY
    ix = on + np.floor(np.arange(-200, 1921) * 0.00025 * rate + 1e-9).astype(int)
    if ix[0] < 0 or ix[-1] >= len(v) or not np.isfinite(v[ix]).all():
        raise ValueError(r)
    end = on + round(0.48 * rate)
    count = int(((v[on - 1 : end - 1] < -10) & (v[on:end] >= -10)).sum())
    return v[ix].astype(np.float32), count


nwb_path = lru_cache(maxsize=1)(nwb)


def prepare():
    cells = designs()
    data = [[read_sweep(r) for r in c["anchors"]] for c in cells]
    (DOC / "recordings.json").write_text(json.dumps(cells, indent=2) + "\n")
    np.savez_compressed(
        DOC / "three-observations.npz",
        voltage=np.array([[v for v, k in row] for row in data]),
        counts=np.array([[k for v, k in row] for row in data]),
    )
    print([(c["name"], len(c["targets"])) for c in cells], flush=True)


if __name__ == "__main__":
    prepare()
