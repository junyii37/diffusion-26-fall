"""Predict fourth-sweep events from the frozen capsule of three real voltages."""

import json

import numpy as np
import torch
from numba import njit, prange, set_num_threads

from . import hh
from .active_data import parameters
from .claim_recordings import DOC
from .response_transfer import DT, predictive_draws
from .spectral_data import multiscale
from .spectral_fit import load_encoder

GAINS = (1.0, 0.75, 1.5, 0.5, 2.0)
LOW = -220.0
STEP = 0.01


@njit(cache=True)
def gate_table():
    table = np.empty((30001, 8))
    for i in range(len(table)):
        a = hh._rates(LOW + i * STEP, -60.0, 600.0)
        for j in range(4):
            table[i, j] = a[j]
            table[i, j + 4] = np.exp(-DT * a[j + 4])
    return table


@njit(cache=True)
def count_response(p, amp, table, bins=None):
    v = -70.0
    m, h, n, s = hh._rates(v, -60.0, 600.0)[:4]
    count = 0
    for tick in range(1000 + 9599):
        gna = p[0] * m**3 * h
        gk = p[1] * n**4 + p[3] * s
        total = gna + gk + p[2]
        drive = 100.0 * amp / p[4] if tick >= 1000 else 0.0
        inf = (53 * gna - 107 * gk - 70 * p[2] + drive) / total
        prev = v
        v = inf + (v - inf) * np.exp(-DT * total)
        if tick >= 1000 and prev < -10.0 and v >= -10.0:
            count += 1
        if bins is not None and tick >= 999 and (tick - 999) % 5 == 0:
            bins[(tick - 999) // 400] += v / 80
        z = (v - LOW) / STEP
        i = int(np.floor(z))
        if 0 <= i < len(table) - 1:
            w = z - i
            a = table[i]
            b = table[i + 1]
            m0 = a[0] + w * (b[0] - a[0])
            h0 = a[1] + w * (b[1] - a[1])
            n0 = a[2] + w * (b[2] - a[2])
            s0 = a[3] + w * (b[3] - a[3])
            m = m0 + (m - m0) * (a[4] + w * (b[4] - a[4]))
            h = h0 + (h - h0) * (a[5] + w * (b[5] - a[5]))
            n = n0 + (n - n0) * (a[6] + w * (b[6] - a[6]))
            s = s0 + (s - s0) * (a[7] + w * (b[7] - a[7]))
        else:
            m0, h0, n0, s0, rm, rh, rn, rs = hh._rates(v, -60.0, 600.0)
            m = m0 + (m - m0) * np.exp(-DT * rm)
            h = h0 + (h - h0) * np.exp(-DT * rh)
            n = n0 + (n - n0) * np.exp(-DT * rn)
            s = s0 + (s - s0) * np.exp(-DT * rs)
    return count


@njit(cache=True, parallel=True)
def count_grid(bank, amps, table):
    out = np.empty((len(bank), len(amps)), np.int32)
    for i in prange(len(bank)):
        for j in range(len(amps)):
            out[i, j] = count_response(bank[i], amps[j], table)
    return out


def check_table(table):
    rng = np.random.default_rng(30317)
    count = 0
    for p, amp in zip(
        parameters(rng.random((256, 5))), rng.uniform(-720, 4400, 256), strict=True
    ):
        stimulus = np.r_[np.zeros(1000), np.full(9600, 100 * amp / p[4])]
        v = hh._integrate(
            p[0],
            p[1],
            stimulus,
            np.zeros(len(stimulus)),
            DT,
            -70.0,
            p[2],
            p[3],
            600.0,
            -60.0,
            0.0,
            -70.0,
        )
        exact = int(((v[999:-1] < -10) & (v[1000:] >= -10)).sum())
        fast = count_response(p, amp, table)
        if fast != exact:
            raise AssertionError((p, amp, fast, exact))
        count += 1
    return count


@torch.inference_mode()
def encode(v):
    feat = np.stack([[multiscale(w.astype(float)) for w in row] for row in v])
    enc = load_encoder()
    slots = torch.tensor([0, 2, 5])
    emb = torch.zeros(len(v), 9, 64)
    mask = torch.zeros(len(v), 9, dtype=torch.bool)
    emb[:, slots] = enc.embed(torch.from_numpy(feat), slots)
    mask[:, slots] = True
    return enc, enc.aggregate(emb, mask)


@torch.inference_mode()
def forecast():
    cells = json.loads((DOC / "recordings.json").read_text())
    with np.load(DOC / "three-observations.npz") as data:
        v, observed = data["voltage"], data["counts"]
    enc, x = encode(v)
    out = [{} for c in cells]
    table = gate_table()
    checks = check_table(table)
    for i, c in enumerate(cells):
        anc = np.array([r["amp"] for r in c["anchors"]])
        amps = np.array([r["amp"] for r in c["targets"]])
        ids = np.argsort(anc)
        out[i]["interpolation"] = {
            "p": np.interp(
                amps, anc[ids], (observed[i, ids] > 0).astype(float)
            ).tolist(),
            "count": np.interp(amps, anc[ids], observed[i, ids]).tolist(),
        }
    for k, u, _ in predictive_draws(enc, x, 190737):
        for i, c in enumerate(cells):
            anc = np.array([r["amp"] for r in c["anchors"]])
            amps = np.array([r["amp"] for r in c["targets"]])
            pars = parameters(u[i].astype(float))
            pars[:, 4] *= anc[0] / 360.0
            counts = count_grid(pars, np.outer(GAINS, anc).ravel(), table).reshape(
                len(pars), len(GAINS), 3
            )
            anchor_medians = np.median(counts, axis=0)
            errs = np.abs(anchor_medians - observed[i]).mean(1)
            gain = GAINS[int(errs.argmin())]
            for label, g in [("frozen", 1.0), ("gain", gain)]:
                ct = count_grid(pars, g * amps, table)
                out[i][label + "/" + k] = {
                    "p": (ct > 0).mean(0).tolist(),
                    "count": np.median(ct, axis=0).tolist(),
                    "gain": g,
                    "anchor_count": anchor_medians[GAINS.index(g)].tolist(),
                }
        print(k, flush=True)
    (DOC / "real-predictions.json").write_text(
        json.dumps(
            {
                "solver_checks": checks,
                "cell_order": [c["name"] for c in cells],
                "methods": out,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    set_num_threads(3)
    forecast()
