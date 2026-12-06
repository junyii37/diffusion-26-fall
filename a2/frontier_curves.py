"""Anchor-only empirical curves, sparse functional regression and HH features."""

import numpy as np

from .cross_current_predict import calibrate_curve, linear, power
from .frontier_proposals import CACHE


def local_coordinate(x, a):
    # Align the three anchors to 0, 1 and 2, continuing the upper segment beyond 2.
    return np.where(x <= a[1], (x - a[0]) / (a[1] - a[0]), 1 + (x - a[1]) / (a[2] - a[1]))


def registration_features(amp, a, y):
    dy = max(np.ptp(y), 2)
    return np.array(
        [
            y[0],
            np.log1p(max(y)),
            (y[1] - y[0]) / dy,
            np.log((a[2] - a[1]) / (a[1] - a[0])),
            np.log(amp[-1]),
            np.log(a[0]),
        ]
    )


def profiled_curves(x, a, y):
    """Thresholded Hill basis with a profiled vertical scale and nonnegative offset."""
    threshold, half, exponent = np.meshgrid(
        np.linspace(0, a[1], 12), [0.12, 0.35, 0.8, 1.5], [1.0, 2.0, 3.0]
    )
    threshold, half, exponent = [v.reshape(-1, 1) for v in (threshold, half, exponent)]

    def shape(level):
        q = (np.maximum(0, level - threshold) / half) ** exponent
        return q / (1 + q)

    f, yy = shape(a), y - y.mean()
    zero = f - f.mean(1, keepdims=True)
    gain = np.maximum(0, zero @ yy / np.maximum(1e-10, (zero**2).sum(1)))
    offset = y.mean() - gain * f.mean(1)
    neg = offset < 0
    gain[neg] = np.maximum(0, f[neg] @ y / np.maximum((f[neg] ** 2).sum(1), 1e-10))
    offset = offset.clip(0)
    err = np.abs(offset[:, None] + gain[:, None] * f - y).mean(1)
    k = np.argmin(err)
    return offset[k] + gain[k] * shape(x)[k]


class CurveLibrary:
    def __init__(self, cells):
        self.donors = np.array([c.donor for c in cells])
        self.x = [c.amp / c.amp.max() for c in cells]
        self.y = [c.counts for c in cells]
        self.keys = np.stack(
            [registration_features(c.amp, c.amp[c.cal], c.counts[c.cal]) for c in cells]
        )
        q = np.quantile(self.keys, [0.25, 0.75], axis=0)
        self.key_scale = np.maximum(q[1] - q[0], [1, 0.2, 0.15, 0.2, 0.1, 0.2])
        self.u = [local_coordinate(c.amp, c.amp[c.cal]) for c in cells]
        self.residuals = [
            (c.counts - linear(c.amp, c.amp[c.cal], c.counts[c.cal]))
            / max(np.ptp(c.counts[c.cal]), 4)
            for c in cells
        ]

    def predict(self, amp, cal, y, group):
        keep = self.donors != group
        x = amp / amp[-1]
        a = x[cal]
        # Training cells also exclude every curve from their own donor.
        curves = np.stack([np.interp(x, xx, yy) for xx, yy in zip(self.x, self.y)])[keep]
        fa = curves[:, cal]
        centered = fa - fa.mean(1, keepdims=True)
        gain = np.maximum(0, centered @ (y - y.mean()) / np.maximum(np.sum(centered**2, 1), 1e-8))
        offset = y.mean() - gain * fa.mean(1)
        residual = np.abs(offset[:, None] + gain[:, None] * fa - y).mean(1)
        best = np.argsort(residual, kind="stable")[:5]
        shape = np.maximum(0, offset[best, None] + gain[best, None] * curves[best])
        donor = calibrate_curve(np.median(shape, 0), x, cal, y)

        mean = curves.mean(0)
        cov = np.cov(curves, rowvar=False)
        noise = max(1, 0.06 * max(y)) ** 2
        gp = mean + cov[:, cal] @ np.linalg.solve(
            cov[np.ix_(cal, cal)] + noise * np.eye(3), y - mean[cal]
        )

        keys = registration_features(amp, amp[cal], y)
        distance = np.sum(((self.keys - keys) / self.key_scale) ** 2, 1)
        distance[~keep] = np.inf
        near = np.argsort(distance, kind="stable")[: min(25, keep.sum())]
        u = local_coordinate(amp, amp[cal])
        errors = np.stack([np.interp(u, self.u[j], self.residuals[j]) for j in near])
        registered = linear(x, a, y) + max(np.ptp(y), 4) * np.median(errors, axis=0)
        return {"donor": donor, "population-GP": gp.clip(0), "registered": registered.clip(0)}


def mechanistic_features(root, key, amp, cal, y, guide):
    path = root / CACHE / f"{key}.npz"
    x = amp / amp[-1]
    held = np.setdiff1d(np.arange(len(amp)), cal)
    predictions = {}
    with np.load(path) as archive:
        np.testing.assert_array_equal(archive["x"], x)
        np.testing.assert_array_equal(archive["anchors"], y)
        for method in ("abc", "diff"):
            screen, replay = archive[method + "_screen"], archive[method + "_replay"]
            anchor = np.abs(screen[:, cal] - y).mean(1)
            guided = anchor + np.abs(screen[:, held] - guide[held]).mean(1)
            for label, loss in (("anchor", anchor), ("guided", guided)):
                elite = replay[np.argsort(loss, kind="stable")[:4]]
                predictions[method + "-" + label] = np.median(elite, axis=0)
            lower, upper = np.quantile(replay, [0.1, 0.9], axis=0)
            predictions[method + "-spread"] = upper - lower
    return predictions


def design_features(amp, cal, y, pred):
    """A native stimulus row contains only design, measured anchors, and forecasts."""
    x = amp / amp[-1]
    a = x[cal]
    u = local_coordinate(x, a)
    scale = max(2.0, np.sqrt(y.max() + 1))
    base = pred["linear"]
    const = np.r_[
        np.log1p(amp[-1]),
        np.log1p(amp[cal]),
        a,
        np.log1p(y),
        (y[1] - y[0]) / scale,
        (y[2] - y[1]) / scale,
    ]
    features = [x, u, np.log1p(amp), base / scale, np.full(len(x), scale)]
    features += [np.full(len(x), v) for v in const]
    for k in ("donor", "power", "Hill", "population-GP", "registered"):
        features.append(np.clip((pred[k] - base) / scale, -30, 30))
    return np.stack(features, axis=1).astype(np.float32)


def add_mechanism(feat, pred, mechanism, y):
    if mechanism == "none":
        return feat
    base, scale = pred["linear"], max(2.0, np.sqrt(y.max() + 1))
    z = [np.clip((pred[mechanism + "-" + k] - base) / scale, -30, 30) for k in ("anchor", "guided")]
    z.append(np.clip(pred[mechanism + "-spread"] / scale, 0, 40))
    return np.column_stack([feat, *z]).astype(np.float32)


def predict_curves(library, amp, cal, y, group):
    x = amp / amp[-1]
    return {
        "linear": linear(x, x[cal], y),
        "power": power(x, x[cal], y),
        "Hill": profiled_curves(x, x[cal], y),
        **library.predict(amp, cal, y, group),
    }
