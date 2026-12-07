"""Exploratory fourth-sweep voltage forecast, separated from scoring."""

import argparse
import json

import numpy as np
import torch
from numba import njit, prange, set_num_threads

from .active_data import parameters
from .claim_recordings import DOC, read_sweep
from .claim_replay import count_response, encode, gate_table
from .response_transfer import predictive_draws


def windows(v):
    return v[..., 200:2120].reshape(*v.shape[:-1], 24, 80).mean(-1)


@njit(cache=True, parallel=True)
def trace_grid(bank, amps, table):
    sums = np.zeros((len(bank), len(amps), 24))
    for i in prange(len(bank)):
        for j in range(len(amps)):
            count_response(bank[i], amps[j], table, sums[i, j])
    return sums


@torch.inference_mode()
def predict():
    cells = json.loads((DOC / "recordings.json").read_text())
    with np.load(DOC / "three-observations.npz") as d:
        v = d["voltage"].astype(float)
    enc, x = encode(v)
    table = gate_table()
    preds = {}
    for k, bank, _ in predictive_draws(enc, x, 190737):
        for i, c in enumerate(cells):
            anc = np.array([r["amp"] for r in c["anchors"]])
            targets = np.array([r["amp"] for r in c["targets"]])
            pars = parameters(bank[i].astype(float))
            pars[:, 4] *= anc[0] / 360.0
            preds[k + "/" + c["name"]] = np.median(trace_grid(pars, targets, table), 0)
            if k == "diffusion":
                order = anc.argsort()
                preds["interpolation/" + c["name"]] = np.column_stack(
                    [
                        np.interp(targets, anc[order], win[order])
                        for win in windows(v[i]).T
                    ]
                )
    np.savez_compressed(DOC / "voltage-predictions.npz", **preds)


def score():
    cells = json.loads((DOC / "recordings.json").read_text())
    pred = np.load(DOC / "voltage-predictions.npz")
    truth = {
        c["name"]: np.stack(
            [windows(read_sweep(r)[0].astype(float)) for r in c["targets"]]
        )
        for c in cells
    }
    errors = {}
    for key, p in pred.items():
        k, name = key.split("/")
        errors.setdefault(k, {})[name] = float(abs(truth[name] - p).mean())
    report = {}
    for source in ("iSteps", "eFEL"):
        report[source] = {
            k: float(np.mean([m[c["name"]] for c in cells if c["source"] == source]))
            for k, m in errors.items()
        }
    (DOC / "voltage-scores.json").write_text(
        json.dumps({"mae_mV": report, "cell_mae_mV": errors}, indent=2) + "\n"
    )
    np.savez_compressed(DOC / "voltage-outcomes.npz", **truth)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("predict", "score"))
    a = p.parse_args()
    torch.set_num_threads(1)
    set_num_threads(2)
    if a.stage == "predict":
        predict()
    else:
        score()
