"""Learn discrete acquisition utilities on paired simulations, then deploy using only the first observation."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .active_data import ART, CUTOFFS, DOC, RUN, read
from .active_observer import features
from .closed_loop_report import paired
from .conditional_bench import NormalizedMLP, optimize
from .waveform_eval import expected_losses, fit_policy

SPECS = {
    "raw-risk": ("raw", "risk"),
    "belief-risk": ("belief", "risk"),
    "joint-risk": ("full", "risk"),
    "posterior-risk": ("full", "smooth"),
    "mixed-risk": ("full", "mixed"),
    "contrastive-design": ("full", "contrast"),
    "direct-design": ("full", "direct"),
}
PROPOSED = ("joint-risk", "posterior-risk", "mixed-risk", "direct-design")


def objective(table, norm):
    return 0.5 * (table["energy"] / norm[0] + table["class_loss"] / norm[1])


def targets(table, norm):
    risk = objective(table, norm)
    smooth = 0.5 * (table["spread"] / norm[0] + table["entropy"] / norm[1])
    return {
        k: a[:, 1:]
        for k, a in {
            "risk": risk,
            "smooth": smooth,
            "mixed": 0.5 * (risk + smooth),
            "contrast": table["contrast"],
            "direct": risk,
        }.items()
    }


def regression(first, losses, kind, seed=6247):
    """Expected utility for eight discrete designs. Hold out complete cells for early stopping."""
    centered = losses - losses.mean(1, keepdims=True)
    centered = (centered - centered.mean()) / max(centered.std(), 1e-7)
    ids = np.random.default_rng(seed).permutation(len(first))
    train, valid = np.split(ids, [round(0.85 * len(ids))])
    torch.manual_seed(seed)
    x = torch.as_tensor(first, dtype=torch.float32)
    net = NormalizedMLP(x[train], losses.shape[1], width=48)

    def loss(m, a, b):
        pred = m(a)
        if kind == "direct":
            # Exact sum over discrete choices; regression stabilizes the finite design bank.
            return ((-pred / 0.3).softmax(1) * b).sum(1).mean() + 0.25 * F.mse_loss(pred, b)
        return F.mse_loss(pred, b)

    net, _ = optimize(
        net, x[train], centered[train], x[valid], centered[valid], loss, seed, epochs=100, batch=128
    )
    return net


def get_net(state):
    center = state["center"]
    m = NormalizedMLP(
        center.repeat(2, 1), state["net.4.bias"].numel(), width=state["net.0.bias"].numel()
    )
    m.load_state_dict(state)
    return m.eval()


@torch.inference_mode()
def score_actions(net, first):
    return net(torch.as_tensor(first, dtype=torch.float32)).numpy()


def paths(data, tables, state, art, seed):
    n = len(data["label"])
    raw = data["features"][:, 0]
    rng = np.random.default_rng(seed)
    out = {
        "fixed": np.full(n, state["fixed"]),
        "random": rng.integers(8, size=n),
        "hand-rule": np.where(raw[:, 2] + raw[:, 22] > 0, 1, 4),
    }
    with np.load(art / "previous-tree.npz") as tree:
        out["previous-tree"] = expected_losses(tree, raw).argmin(1)
    for k, (source, _) in SPECS.items():
        out[k] = score_actions(get_net(state["policy"][k]), features(data, tables, source)).argmin(
            1
        )
    for i, t in enumerate(CUTOFFS):
        out[f"prefix-{t:g}ms"] = score_actions(
            get_net(state["prefix"][i]), features(data, tables, cutoff=i)
        ).argmin(1)
    return out


def freeze(run, art):
    d = read(run, "design")
    t = read(run, "outcomes-design")
    norm = [float(t[k][:, 0].mean()) for k in ("energy", "class_loss")]
    losses = targets(t, norm)
    fixed = int(losses["risk"].mean(0).argmin())
    state = {"norm": norm, "fixed": fixed, "policy": {}, "prefix": []}
    fit_policy(d["features"][:, 0], losses["risk"], art / "previous-tree.npz")
    for k, (source, target) in SPECS.items():
        state["policy"][k] = regression(features(d, t, source), losses[target], target).state_dict()
    for i in range(len(CUTOFFS)):
        state["prefix"].append(
            regression(features(d, t, cutoff=i), losses["mixed"], "mixed").state_dict()
        )
    ds, ts = read(run, "select"), read(run, "outcomes-select")
    choice = paths(ds, ts, state, art, 31099)
    risk = objective(ts, norm)
    val = {k: float(risk[np.arange(len(a)), a + 1].mean()) for k, a in choice.items()}
    state["chosen"] = min(PROPOSED, key=val.get)
    state["validation"] = val
    torch.save(state, art / "policy.pt")
    print("frozen", state["chosen"], state["fixed"], val, flush=True)


def evaluate(split, run, art, doc):
    state = torch.load(art / "policy.pt", weights_only=True)
    data, table = read(run, split), read(run, "outcomes-" + split)
    risk = objective(table, state["norm"])
    p = paths(data, table, state, art, 31331)
    n = len(risk)
    pick = p[state["chosen"]]
    order = np.random.default_rng(45551).permutation(n)
    p["shuffled"] = np.empty_like(pick)
    p["shuffled"][order] = pick[np.roll(order, 1)]
    p["oracle"] = risk[:, 1:].argmin(1)
    p["first"] = np.full(n, -1)
    for idx in range(8):
        p[f"constant-{idx}"] = np.full(n, idx)
    row = np.arange(n)
    means = {}
    delta = {}
    for k, a in p.items():
        b = a + 1
        means[k] = {
            "joint": float(risk[row, b].mean()),
            "histogram": np.bincount(b, minlength=9).tolist(),
        }
        means[k].update(
            {
                m: table[m][row, b].mean(0).tolist()
                for m in ("energy", "class_loss", "correct", "silent", "ae", "cover", "width")
            }
        )
        if not k.startswith("constant-"):
            delta[k] = paired(risk[row, b] - risk[row, p["fixed"] + 1])
    rel = {
        k: paired(risk[row, pick + 1] - risk[row, p[k] + 1])
        for k in ("shuffled", "previous-tree", "raw-risk", "contrastive-design")
    }
    early = {}
    for i, t in enumerate(CUTOFFS):
        early[str(t)] = {
            k: table[f"early{i}/{k}"].mean(0).tolist()
            for k in ("energy", "ae", "cover", "width", "class_loss")
        }
    report = {
        "n": n,
        "chosen": state["chosen"],
        "fixed": state["fixed"],
        "norm": state["norm"],
        "validation": state["validation"],
        "methods": means,
        "minus_fixed": delta,
        "chosen_minus": rel,
        "prefix_only": early,
    }
    (doc / f"design-{split}.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        doc / f"design-{split}-scores.npz",
        unit=data["unit"],
        label=data["label"],
        seeds=data["seeds"],
        risk=risk,
        energy=table["energy"],
        log_loss=table["class_loss"],
        first=data["features"][:, 0],
        observed_second=data["features"][row, pick + 1],
        **{"action/" + k: v for k, v in p.items()},
    )
    print(split, state["chosen"], delta[state["chosen"]], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "score"))
    p.add_argument("--art", type=Path, default=ART)
    p.add_argument("--run", type=Path, default=RUN)
    p.add_argument("--doc", type=Path, default=DOC)
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.stage == "freeze":
        freeze(a.run, a.art)
    else:
        for s in ("test", "repeat"):
            evaluate(s, a.run, a.art, a.doc)
