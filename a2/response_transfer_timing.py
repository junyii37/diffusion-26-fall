"""Batch-one CPU timing from three cached waveform summaries to three new-event probabilities."""

import json
from time import perf_counter_ns

import numpy as np
import torch
from numba import set_num_threads
from scipy.special import ndtr, ndtri

from .active_data import ART as ACTIVE
from .active_transfer import spline
from .conditional_bench import Mixture, NormalizedMLP
from .response_transfer import ART, DOC, DRAWS, response
from .spectral_design import spectral
from .spectral_fit import load_diffusion, load_encoder


@torch.inference_mode()
def measure():
    torch.set_num_threads(1)
    set_num_threads(1)
    enc, diff = load_encoder(), load_diffusion()
    cfg = torch.load(ART / "protocol.pt", weights_only=True)
    head = NormalizedMLP(cfg["x"], 3)
    head.load_state_dict(cfg["state"])
    md = torch.load(ART / "mdn.pt", weights_only=True)
    fd = torch.load(ART / "flow.pt", weights_only=True)
    mdn = Mixture(md["x"], 6)
    mdn.load_state_dict(md["state"])
    flow = spline(fd["x"].numpy(), fd["u"].numpy())
    flow.load_state_dict(fd["state"])
    flow.eval()
    order = torch.tensor(torch.load(ACTIVE / "spectral-policy.pt", weights_only=True)["fixed"][:3])
    f = spectral("valid")["f"]
    mask = torch.zeros(1, 9, dtype=torch.bool)
    mask[:, order] = True
    residuals = cfg["resid"].numpy()
    times = {
        k: [] for k in ("diffusion", "mdn", "flow", "point", "point-residual", "target-trained")
    }
    rng = np.random.default_rng(24177)
    torch.manual_seed(43121)
    for step, i in enumerate(rng.choice(len(f), 148, replace=False)):
        for name in rng.permutation(list(times)):
            tic = perf_counter_ns()
            e = torch.zeros(1, 9, 64)
            e[:, order] = enc.embed(torch.from_numpy(f[i : i + 1, order]), order)
            x = enc.aggregate(e, mask)
            if name in ("point", "point-residual"):
                out = enc.direct(x).sigmoid().numpy()
                p_sync = out[0, 0]
                bank = out[:, 1:]
                if name == "point-residual":
                    bank = ndtr(
                        ndtri(bank.clip(1e-7, 1 - 1e-7))
                        + residuals[rng.integers(len(residuals), size=DRAWS)]
                    )
            elif name == "target-trained":
                p_sync = enc.direct(x).sigmoid().numpy()[0, 0]
                probabilities = head(x).sigmoid().numpy()[0]
            else:
                if name == "diffusion":
                    u = torch.special.ndtr(diff(torch.randn(128, 6), x)).numpy()
                elif name == "mdn":
                    u = mdn.draws(x, 128, 90071 + step)[0]
                else:
                    u = torch.special.ndtr(flow.sample((128,), condition=x)).numpy()[:, 0]
                p_sync = (0.5 + (u[:, 5] >= 0.5).sum()) / 129
                bank = u[:DRAWS, :5]
            mid = perf_counter_ns()
            if name != "target-trained":
                probabilities = response(bank, cfg["currents"]).mean(0)
            end = perf_counter_ns()
            if not (0 <= p_sync <= 1 and np.isfinite(probabilities).all()):
                raise ValueError("Invalid probabilities")
            if step >= 20:
                times[name].append([(mid - tic) / 1e6, (end - tic) / 1e6])
    report = {
        k: {
            "n": len(v),
            "readout_ms_p50_p95": np.quantile(np.asarray(v)[:, 0], [0.5, 0.95]).tolist(),
            "all_three_queries_ms_p50_p95": np.quantile(np.asarray(v)[:, 1], [0.5, 0.95]).tolist(),
        }
        for k, v in times.items()
    }
    (DOC / "timing.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(DOC / "timing.npz", **times)


if __name__ == "__main__":
    measure()
