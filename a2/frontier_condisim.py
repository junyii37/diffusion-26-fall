"""ConDiSim HH DDPM, adapted to the common nine-parameter/three-count task.

The reference for the widths, noise schedule, optimizer and reverse kernel is
Nautiyal, Hellander & Singh (AISTATS 2026), hh/hh_main.py at 965a8f53.
"""

import argparse
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn

from .frontier_data import ROOT
from .frontier_design_fit import ART, training_pairs


class ConditionalDDPM(nn.Module):
    def __init__(self, physical, contexts):
        super().__init__()
        self.register_buffer("mean_p", physical.mean(0))
        self.register_buffer("sd_p", physical.std(0, unbiased=False).clamp_min(1e-7))
        self.register_buffer("mean_x", contexts.mean(0))
        self.register_buffer("sd_x", contexts.std(0, unbiased=False).clamp_min(1e-7))
        widths = (physical.size(1) + contexts.size(1) + 1, 256, 256, 236)
        layers = []
        for a, b in zip(widths, widths[1:]):
            layers.extend((nn.Linear(a, b), nn.LeakyReLU(0.1)))
        self.predict_noise = nn.Sequential(*layers, nn.Linear(widths[-1], physical.size(1)))
        beta = 0.0001 + (0.02 - 0.0001) * torch.linspace(0, 1, 300).square()
        self.register_buffer("beta", beta)
        self.register_buffer("abar", (1 - beta).cumprod(0))

    def forward(self, noisy, x, t):
        return self.predict_noise(torch.cat((noisy, x, t[:, None] / len(self.beta)), dim=1))

    def loss(self, truth, x, t, noise):
        abar = self.abar[t, None]
        noisy = (abar + 1e-5).sqrt() * truth + (1 - abar + 1e-5).sqrt() * noise
        return nn.functional.mse_loss(self(noisy, x, t), noise)

    def _reverse(self, normalized_context, generator):
        x = normalized_context
        state = torch.randn(len(x), len(self.mean_p), generator=generator)
        for i in range(len(self.beta) - 1, -1, -1):
            t = torch.full((len(x),), i)
            noise_estimate = self(state, x, t)
            beta = self.beta[i]
            state = (state - beta / (1 - self.abar[i] + 1e-5).sqrt() * noise_estimate) / (
                1 - beta + 1e-5
            ).sqrt()
            if i:
                state += (beta + 1e-5).sqrt() * torch.randn(state.shape, generator=generator)
        return state * self.sd_p + self.mean_p

    @torch.no_grad()
    def posterior(self, context, draws=128, seed=78502):
        gen = torch.Generator().manual_seed(seed)
        results = []
        for chunk in context.split(16):
            x = ((chunk - self.mean_x) / self.sd_x).repeat_interleave(draws, dim=0)
            results.append(self._reverse(x, gen).reshape(len(chunk), draws, -1))
        return torch.cat(results).double().numpy()

    @torch.no_grad()
    def selected_posterior(self, context, selected, seed):
        # Draw the costly DDPM component only at positions allocated to it.
        # Unfilled slots are NaN so a mistaken mixture choice fails visibly.
        mask = torch.as_tensor(selected, dtype=torch.bool)
        if mask.ndim != 2 or len(mask) != len(context):
            raise ValueError("Selection mask must have one row per observation")
        gen = torch.Generator().manual_seed(seed)
        output = torch.full((*mask.shape, len(self.mean_p)), float("nan"))
        normalized = (context - self.mean_x) / self.sd_x
        for offset in range(0, len(mask), 16):
            block = mask[offset : offset + 16]
            rows, slots = torch.where(block)
            if len(rows):
                output[offset + rows, slots] = self._reverse(normalized[offset + rows], gen)
        return output.double().numpy()


def fit(root, old, folder, seed):
    x, latent, train, valid = training_pairs(root, old)
    physical = torch.special.ndtr(latent)
    torch.manual_seed(seed)
    model = ConditionalDDPM(physical[train], x[train])
    x = (x - model.mean_x) / model.sd_x
    p = (physical - model.mean_p) / model.sd_p
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5)
    vrng = torch.Generator().manual_seed(66190)
    val_t = torch.randint(300, (len(valid),), generator=vrng)
    val_noise = torch.randn(p[valid].shape, generator=vrng)
    best = float("inf")
    state = None
    for epoch in range(1, 1001):
        for ix in train[torch.randperm(len(train))].split(128):
            t = torch.randint(300, (len(ix),))
            optimizer.zero_grad()
            model.loss(p[ix], x[ix], t, torch.randn_like(p[ix])).backward()
            optimizer.step()
        with torch.no_grad():
            val = float(model.loss(p[valid], x[valid], val_t, val_noise))
        schedule.step(val)
        if val < best:
            best, state, best_epoch = val, deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= 20:
            break
    if state is None:
        raise ValueError("Non-finite ConDiSim validation loss")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "condisim.pt"
    tmp = path.with_suffix(".tmp")
    torch.save({"state": state, "best_epoch": best_epoch, "last_epoch": epoch, "seed": seed}, tmp)
    tmp.replace(path)
    print("ConDiSim", seed, "selected epoch", best_epoch, "of", epoch, flush=True)


def load(folder):
    bundle = torch.load(folder / "condisim.pt", weights_only=True, map_location="cpu")
    model = ConditionalDDPM(torch.zeros(2, 9), torch.zeros(2, 6))
    model.load_state_dict(bundle["state"])
    return model.eval()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=ROOT)
    cli.add_argument("--design", type=Path, default=Path("runs/cross-current"))
    cli.add_argument("--out", type=Path, default=ART)
    cli.add_argument("--seed", type=int, default=71)
    args = cli.parse_args()
    torch.set_num_threads(1)
    fit(args.run, args.design, args.out, args.seed)
