"""Live one-cell entry point for the two best readouts with calibrated early stopping."""

import json

import numpy as np
import torch

from .active_data import ART, CURRENT_PA, parameters
from .active_design import get_net
from .joint_input_data import PRE, WIDTH
from .spectral_data import multiscale
from .spectral_fit import load_diffusion, load_encoder

MENU = np.row_stack((np.array([360, 360]), CURRENT_PA))


class PulseSession:
    """Ask for current_pA, measure one sweep, then call observe. The decision sees no later sweep."""

    def __init__(self, model="diffusion", policy="fixed", cap=5, seed=731):
        if (
            model not in ("diffusion", "direct")
            or policy not in ("fixed", "adaptive", "random")
            or cap not in (5, 9)
        ):
            raise ValueError("Use a calibrated model, policy and cap")
        self.model, self.policy, self.cap = model, policy, cap
        self.encoder = load_encoder()
        self.posterior = load_diffusion() if model == "diffusion" else None
        state = torch.load(ART / "spectral-policy.pt", weights_only=True)
        self.net = get_net(state["policy"])
        self.order = (
            state["fixed"]
            if policy != "random"
            else [0, *(1 + np.random.default_rng(seed).permutation(8))]
        )
        self.threshold = json.loads((ART / "spectral-workpoints.json").read_text())[
            f"{cap}/{policy}/{model}"
        ]["threshold"]
        self.emb = torch.zeros(1, 9, 64)
        self.seen = torch.zeros(1, 9, dtype=torch.bool)
        self.noise = torch.randn(128, 6, generator=torch.Generator().manual_seed(seed))
        self.action = 0
        self.done = False

    @property
    def current_pA(self):
        return None if self.done else MENU[self.action].copy()

    @torch.inference_mode()
    def observe(self, voltage):
        v = np.asarray(voltage)
        if v.shape != (PRE + 2 * WIDTH + 1,) or not np.isfinite(v).all():
            raise ValueError("Expected one finite 530-ms voltage record sampled every 0.25 ms")
        return self.observe_features(multiscale(v))

    @torch.inference_mode()
    def observe_features(self, features):
        if self.done:
            raise ValueError("This acquisition has already stopped")
        if self.seen[0, self.action]:
            raise ValueError("Repeated query")
        ff = torch.as_tensor(features, dtype=torch.float32).reshape(1, 1, -1)
        if ff.size(2) != self.encoder.center.size(1) or not torch.isfinite(ff).all():
            raise ValueError("Expected one complete finite waveform feature vector")
        self.emb[0, self.action] = self.encoder.embed(ff, torch.tensor([self.action]))[0, 0]
        self.seen[0, self.action] = True
        x = self.encoder.aggregate(self.emb, self.seen)
        draws = None
        if self.model == "direct":
            p = float(self.encoder.direct(x)[0, 0].sigmoid())
        else:
            z = self.posterior(self.noise, x)
            draws = parameters(torch.special.ndtr(z[:, :5]).numpy())
            p = float((0.5 + (z[:, 5] >= 0).sum()) / 129)
        t = int(self.seen.sum())
        self.done = max(p, 1 - p) >= self.threshold or t == self.cap
        if not self.done:
            if self.policy == "adaptive":
                xx = torch.cat((x, self.seen[:, 1:].float()), 1)
                costs = self.net(xx).masked_fill(self.seen[:, 1:], torch.inf)
                self.action = 1 + int(costs.argmin())
            else:
                self.action = self.order[t]
        return {
            "p_sync": p,
            "class": int(p >= 0.5),
            "shots": t,
            "stop": self.done,
            "next_pA": self.current_pA,
            "parameters": draws,
        }
