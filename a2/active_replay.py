"""Causal streaming decision, cloud wall-clock latency and morphology-matched Allen replay."""

import argparse
import io
import json
import pickle
import socket
import struct
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from .active_data import ART, CURRENT_PA, CUTOFFS, DOC, RUN, parameters, prefix_features
from .active_design import get_net
from .active_fit import load_student
from .active_observer import FULL, classifiers
from .closed_loop_synapse import trace_features
from .cross_current_external import blob
from .joint_input_data import PRE, RECORD_DT, WIDTH


class StreamingController:
    """A decision consumes only the pre-stimulus baseline and the currently available samples."""

    def __init__(self, art, seed=73177):
        self.net = {k: load_student(art, k) for k in ("prefix", FULL)}
        self.clf = {k: classifiers(art, k)[0] for k in self.net}
        state = torch.load(art / "policy.pt", weights_only=True, map_location="cpu")
        self.full = get_net(state["policy"][state["chosen"]])
        self.prefix = [get_net(s) for s in state["prefix"]]
        self.identity = np.eye(len(CUTOFFS), dtype=np.float32)
        self.rng = torch.Generator().manual_seed(seed)

    @torch.inference_mode()
    def decide(self, buffer, t, amplitude=360):
        if amplitude <= 0 or not np.isfinite(amplitude):
            raise ValueError("Expected a positive first current")
        if t == 480:
            if len(buffer) != PRE + 2 * WIDTH + 1:
                raise ValueError("Incomplete full trace")
            f = np.r_[
                trace_features(buffer), *[prefix_features(buffer, s) for s in (0.5, 10, 100)]
            ].astype(np.float32)
            x = np.r_[f, np.zeros(len(f) + 3, dtype=np.float32)]
            kind, policy = FULL, self.full
        else:
            i = CUTOFFS.index(t)
            f = np.r_[prefix_features(buffer, t), self.identity[i]]
            x = f
            kind, policy = "prefix", self.prefix[i]
        xx = torch.from_numpy(x).reshape(1, -1)
        z = torch.randn(128, 5, generator=self.rng)
        samples = torch.special.ndtr(self.net[kind](z, xx)).numpy()
        p = float(self.clf[kind](xx).sigmoid().item())
        inputs = np.r_[f, samples.mean(0), samples.std(0), p].astype(np.float32)
        action = int(policy(torch.from_numpy(inputs)[None]).argmin(1).item())
        vals = parameters(samples)
        vals[:, 4] *= amplitude / 360
        return vals, p, CURRENT_PA[action] * (amplitude / 360)


def sources(run, doc):
    source = json.loads((doc / "morphology-source.json").read_text())
    root = run / "inputs"
    root.mkdir(exist_ok=True, parents=True)
    for cell, hashes in source["specimens"].items():
        base = f"https://raw.githubusercontent.com/mackelab/jaxley_experiments/{source['revision']}/nex/fig3_l5pc/notebooks/03_allen_fits/cell_types/specimen_{cell}/"
        path = Path("runs/cross-current/raw") / f"{cell}.pkl"
        path.parent.mkdir(exist_ok=True, parents=True)
        data = pickle.loads(blob(path, base + "ephys_01.pkl", hashes["ephys_01.pkl"]))
        morph = blob(
            root / f"{cell}.swc", base + "reconstruction.swc", hashes["reconstruction.swc"]
        )
        t = np.asarray(data["time"]) * 1000
        current = np.asarray(data["stimulus"]) * 1000
        amp = float(current.max())
        on = np.flatnonzero(current > amp * 0.5)
        dt = float(np.median(np.diff(t)))
        if not np.allclose([t[on[0]], t[on[-1]] + dt], [270, 1270], atol=0.02):
            raise ValueError("Unexpected stimulus timing")
        grid = t[on[0]] + np.arange(-PRE, 2 * WIDTH + 1) * RECORD_DT
        idx = np.searchsorted(t, grid, side="right") - 1
        if np.any(t[idx] > grid) or np.min(idx) < 0:
            raise ValueError("Noncausal sampling")
        voltage = np.asarray(data["response"])[idx] - 14.0
        yield cell, amp, voltage, morph


def surface(raw):
    """Soma sphere plus lateral frusta. Parent and child points are in micrometres."""
    swc = np.loadtxt(io.BytesIO(raw))
    if np.any(swc[:, 5] < 0):
        raise ValueError("Negative SWC radius")
    by_id = {int(r[0]): r for r in swc}
    soma = [r for r in swc if r[1] == 1]
    if len(soma) != 1:
        raise ValueError("Expected single-point Allen soma")
    area = {1: float(4 * np.pi * soma[0][5] ** 2), 2: 0.0, 3: 0.0, 4: 0.0}
    for row in swc:
        _, kind, *_ = row
        if kind == 1:
            continue
        par = by_id[int(row[-1])]
        r1, r2 = par[5], row[5]
        length = np.linalg.norm(par[2:5] - row[2:5])
        if par[1] == 1:
            length = max(0, length - par[5])
            r1 = r2
        area[int(kind)] += float(np.pi * (r1 + r2) * np.hypot(length, r2 - r1))
    return {
        "soma_dendrite": area[1] + area[3] + area[4],
        "with_axon": sum(area.values()),
        "compartments": area,
    }


def replay(run, art, doc):
    ctrl = StreamingController(art)
    rows = {}
    series = {}
    source = list(sources(run, doc))
    for cell, amp, v, swc in source:
        morph = surface(swc)
        limits = np.array([8000, 24000]) * amp / 360
        row = {
            "first_pA": amp,
            "morphology": morph,
            "prior_range": limits.tolist(),
            "prior_median": float(limits.mean()),
            "cuts": {},
        }
        for t in (*CUTOFFS, 480):
            stop = PRE + int(t / RECORD_DT) + 1
            samples, p, cmd = ctrl.decide(v[:stop], t, amp)
            low, med, hi = np.quantile(samples[:, 4], [0.05, 0.5, 0.95])
            row["cuts"][str(t)] = {
                "area90": [low, med, hi],
                "next_pA": cmd.tolist(),
                "p_sync": p,
                "covers_reconstruction": bool(low <= morph["soma_dendrite"] <= hi),
            }
            series[f"{cell}/{t}"] = samples
        rows[cell] = row
    (doc / "morphology.json").write_text(json.dumps(rows, indent=2) + "\n")
    np.savez_compressed(doc / "morphology-draws.npz", **series)


def latency(run, art, doc, reps, name="latency"):
    source = list(sources(run, doc))
    ctrl = StreamingController(art)
    all_times = {}
    summary = {}
    with _loopback() as pair:
        tx, rx = pair
        for t in (*CUTOFFS, 480):
            buffers = [(v[: PRE + int(t / RECORD_DT) + 1], amp) for _, amp, v, _ in source]
            elapsed = []
            for j in range(reps + 100):
                buf, amp = buffers[j % len(buffers)]
                start = perf_counter_ns()
                samples, _p, cmd = ctrl.decide(buf, t, amp)
                tx.send(struct.pack("dd", *cmd))
                received = rx.recv(16)
                elapsed.append((perf_counter_ns() - start) / 1e6)
                if struct.unpack("dd", received) != tuple(cmd) or samples.shape != (128, 5):
                    raise ValueError("Command echo")
            timer = np.asarray(elapsed[100:])
            all_times[str(t)] = timer
            summary[str(t)] = {
                "n": len(timer),
                "software_ms_p50_p95": np.quantile(timer, [0.5, 0.95]).tolist(),
                "from_onset_ms_p50_p95": np.quantile(timer + t, [0.5, 0.95]).tolist(),
                "within_1ms": float((timer + t <= 1).mean()),
            }
    np.savez_compressed(doc / f"{name}.npz", **all_times)
    (doc / f"{name}.json").write_text(json.dumps(summary, indent=2) + "\n")


@contextmanager
def _loopback():
    a, b = socket.socketpair(type=socket.SOCK_DGRAM)
    with a, b:
        yield a, b


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("replay", "latency"))
    cli.add_argument("--run", type=Path, default=RUN)
    cli.add_argument("--art", type=Path, default=ART)
    cli.add_argument("--doc", type=Path, default=DOC)
    cli.add_argument("--reps", type=int, default=1000)
    cli.add_argument("--name", choices=("latency", "latency-repeat"), default="latency")
    a = cli.parse_args()
    torch.set_num_threads(1)
    if a.mode == "replay":
        replay(a.run, a.art, a.doc)
    else:
        latency(a.run, a.art, a.doc, a.reps, a.name)
