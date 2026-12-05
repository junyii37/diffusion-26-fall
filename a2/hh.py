"""Two-conductance HH model adapted from the sbi v0.26.1 tutorial (Apache-2.0).

Source and modifications are documented in third_party/README.md.
"""
import numpy as np
from numba import njit

DT = 0.01  # ms
TIME = np.arange(12001) * DT
ON, OFF = 1000, 11000
CURRENT = np.zeros_like(TIME)
CURRENT[ON:OFF] = 5e-4 / (np.pi * (70e-4) ** 2)  # µA/cm²
LOW = np.array([0.5, 1e-4])
HIGH = np.array([80.0, 15.0])
PARAMETERS = ("g_Na", "g_K")  # mS/cm²
FEATURES = ("n_spikes", "rest_mean_mV", "rest_sd_mV", "stim_mean_mV",
            "stim_variance_mV2", "stim_skew", "stim_kurtosis")


@njit(cache=True)
def _efun(z):
    return 1.0 - z / 2 if abs(z) < 1e-4 else z / np.expm1(z)


@njit(cache=True)
def _rates(v, v_threshold, tau_max):
    # Steady states and inverse time constants of the m, h, n and p gates.
    shift = v - v_threshold
    a_m, b_m = 1.28 * _efun(-0.25 * (shift - 13)), 1.4 * _efun(0.2 * (shift - 40))
    a_h, b_h = 0.128 * np.exp(-(shift - 17) / 18), 4 / (1 + np.exp(-0.2 * (shift - 40)))
    a_n, b_n = 0.16 * _efun(-0.2 * (shift - 15)), 0.5 * np.exp(-(shift - 10) / 40)
    p_inf = 1 / (1 + np.exp(-0.1 * (v + 35)))
    p_rate = (3.3 * np.exp(0.05 * (v + 35)) + np.exp(-0.05 * (v + 35))) / tau_max
    return (a_m / (a_m + b_m), a_h / (a_h + b_h), a_n / (a_n + b_n), p_inf,
            a_m + b_m, a_h + b_h, a_n + b_n, p_rate)


@njit(cache=True)
def _integrate(g_na, g_k, current, noise, dt, initial_voltage, g_leak, g_m,
               tau_max, v_threshold, sigma, e_leak):
    voltage = np.empty(len(current))
    v = voltage[0] = initial_voltage
    m, h, n, p = _rates(v, v_threshold, tau_max)[:4]
    for i in range(1, len(voltage)):
        sodium = g_na * m**3 * h
        potassium = g_k * n**4 + g_m * p
        total = sodium + potassium + g_leak
        drive = 53 * sodium - 107 * potassium + g_leak * e_leak + current[i - 1]
        v_inf = (drive + sigma * noise[i - 1] / np.sqrt(dt)) / total
        v = voltage[i] = v_inf + (v - v_inf) * np.exp(-dt * total)
        m0, h0, n0, p0, rm, rh, rn, rp = _rates(v, v_threshold, tau_max)
        m = m0 + (m - m0) * np.exp(-dt * rm)
        h = h0 + (h - h0) * np.exp(-dt * rh)
        n = n0 + (n - n0) * np.exp(-dt * rn)
        p = p0 + (p - p0) * np.exp(-dt * rp)
    return voltage


def simulate(theta, seed, current=CURRENT, dt=DT, initial_voltage=-70.0):
    # Match the tutorial's per-trace Gaussian current noise for a given seed.
    noise = np.random.RandomState(int(seed)).standard_normal(len(current) - 1)
    if len(theta) == 2:
        return _integrate(*theta, current, noise, dt, initial_voltage, .1, .07, 600., -60., .1, -70.)
    g_na, g_k, g_leak, g_m, tau_max, neg_vt, sigma, neg_el = theta
    return _integrate(g_na, g_k, current, noise, dt, initial_voltage, g_leak, g_m,
                      tau_max, -neg_vt, sigma, -neg_el)


def summarize(voltage, on=ON, off=OFF, dt=DT):
    """Seven tutorial features. The second central moment is a variance."""
    rising = np.maximum(voltage, -10.0)
    rising[:-1][np.diff(rising) < 0] = -10.0
    peaks = np.flatnonzero(np.diff(rising) < 0)
    peaks = peaks[(peaks > on) & (peaks < off)]
    count = np.count_nonzero(np.diff(peaks * dt, prepend=-np.inf) > 0.5)
    stim = voltage[on + 1:off]
    centered = stim - stim.mean()
    std = stim.std()
    normalized = centered / std if std else np.zeros_like(centered)
    return np.array([count, voltage[:on].mean(), voltage[int(0.9 * on):on].std(),
                     stim.mean(), std**2, np.mean(normalized**3), np.mean(normalized**4)])
