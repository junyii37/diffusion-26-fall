"""Retrospective policy-only replacement on the archived three-conductance task."""

import json

import numpy as np
import torch

from .active_data import ART, DOC, read
from .active_design import regression, score_actions
from .closed_loop_report import paired
from .waveform_data import ART as OLD_ART
from .waveform_data import DOC as OLD_DOC
from .waveform_data import RUN as OLD_RUN
from .waveform_eval import action_scores
from .waveform_fit import load_student
from .waveform_joint import combine


def run():
    d = read(OLD_RUN, "design")
    pred = action_scores(
        read(OLD_RUN, "train"), d, load_student(OLD_ART), np.random.default_rng(5221)
    )
    scale = json.loads((OLD_ART / "joint-scales.json").read_text())
    loss = combine(pred, scale)[:, 1:, 0]
    net = regression(d["features"][:, 0], loss, "direct")
    torch.save(net.state_dict(), ART / "legacy-wave-policy.pt")
    out = {}
    scores = {}
    for s in ("joint-test", "joint-repeat"):
        with np.load(OLD_DOC / f"{s}-scores.npz") as z:
            perf = z["scores"][:, :, 0]
            row = np.arange(len(perf))
            actions = score_actions(net, z["first"]).argmin(1)
            v = perf[row, actions + 1]
            refs = {k: perf[row, z[k] + 1] for k in ("fixed", "adaptive", "random")}
        out[s] = {
            "n": len(v),
            "direct": float(v.mean()),
            "means": {k: float(a.mean()) for k, a in refs.items()},
            "paired": {k: paired(v - a) for k, a in refs.items()},
        }
        scores.update(
            {s + "/choices": actions, s + "/direct": v, **{s + "/" + k: a for k, a in refs.items()}}
        )
    (DOC / "legacy-wave.json").write_text(json.dumps(out, indent=2) + "\n")
    np.savez_compressed(DOC / "legacy-wave.npz", **scores)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
