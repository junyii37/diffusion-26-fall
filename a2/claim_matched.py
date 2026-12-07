"""Match the real anchor geometry and fourth-pulse width in controlled simulation."""

import json

import numpy as np
import torch
from numba import set_num_threads

from .active_data import parameters
from .claim_recordings import DOC
from .claim_replay import count_grid, gate_table
from .joint_input_data import features
from .response_transfer import predictive_draws
from .spectral_design import spectral
from .spectral_fit import load_encoder


@torch.inference_mode()
def score():
    sums = {}
    enc = load_encoder()
    slots = torch.tensor([0, 2, 5])
    n = 256
    table = gate_table()
    amps = np.array([720.0])
    second = 2 + (len(features(np.zeros(2121))[0]) - 2) // 2
    for split, salt in (("test", 431337), ("repeat", 431339)):
        d = spectral("spectral-" + split)
        f = d["f"][:n, slots.numpy()]
        mask = torch.zeros(n, 9, dtype=torch.bool)
        emb = torch.zeros(n, 9, 64)
        emb[:, slots] = enc.embed(torch.from_numpy(f), slots)
        mask[:, slots] = True
        x = enc.aggregate(emb, mask)
        y = count_grid(parameters(d["unit"][:n, :5]), amps, table)[:, 0]
        count = f[:, :, 2] + f[:, :, second]
        # +720 lies halfway between +360 (slot 0) and +1080 (slot 5).
        outcomes = {
            "interpolation": ((count[:, [0, 2]] > 0).mean(1), count[:, [0, 2]].mean(1))
        }
        for k, bank, _ in predictive_draws(enc, x, salt):
            raw = count_grid(
                parameters(bank.astype(float).reshape(-1, 5)), amps, table
            ).reshape(n, -1)
            outcomes[k] = ((raw > 0).mean(1), np.median(raw, axis=1))
        sums[split] = {
            "n": n,
            "event_rate": float((y > 0).mean()),
            "methods": {
                k: {
                    "brier": float(((p - (y > 0)) ** 2).mean()),
                    "mae": float(abs(m - y).mean()),
                }
                for k, (p, m) in outcomes.items()
            },
        }
        np.savez_compressed(
            DOC / f"matched-{split}.npz",
            truth=y,
            **{k: np.stack(v) for k, v in outcomes.items()},
        )
    (DOC / "matched.json").write_text(json.dumps(sums, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    set_num_threads(2)
    score()
