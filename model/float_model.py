"""Independent floating-point reference models (PFB+FFT and Direct-Form filter bank)."""

from __future__ import annotations

import numpy as np

from .coefficients import generate_prototype_float
from .config import ChannelizerConfig


def run_float_pfb_channelizer(
    x: np.ndarray,
    cfg: ChannelizerConfig,
    h: np.ndarray | None = None,
) -> np.ndarray:
    """Critically sampled PFB + forward FFT analysis filter bank (float64).

    Parameters
    ----------
    x : 1-D complex array of length N. Incomplete trailing frame (< M samples) is discarded.
    cfg : ChannelizerConfig
    h : optional prototype filter coefficients of length P * M.

    Returns
    -------
    y : complex128 array of shape (num_frames, M), where
        num_frames = len(x) // M, and y[m, k] is channel k (natural FFT order) at frame m.

    Exact mathematical definition (frame m ends at input sample n_m = m*M + M - 1):
        v_m[q] = sum_{p=0}^{P-1} h[p*M + (M - 1 - q)] * x[(m - p)*M + q],  q = 0..M-1
        y_m[k] = sum_{q=0}^{M-1} v_m[q] * exp(-j*2*pi*k*q/M),              k = 0..M-1
    Zero-padding is assumed for sample indices < 0 (matching zero-initialized delay line after reset).
    """
    M = cfg.num_channels
    P = cfg.taps_per_phase
    x_c = np.asarray(x, dtype=np.complex128).ravel()
    num_frames = x_c.size // M
    if num_frames == 0:
        return np.zeros((0, M), dtype=np.complex128)

    if h is None:
        h = generate_prototype_float(cfg)
    h = np.asarray(h, dtype=np.float64).ravel()
    if h.size != P * M:
        raise ValueError(f"Expected prototype length {P * M}, got {h.size}")

    # Reshape prototype into (P, M) and reverse phase index so column q holds h[p*M + (M-1-q)]
    h_poly = h.reshape(P, M)[:, ::-1]

    # Delay line per phase q: history[p, q] stores x[(m - p)*M + q]
    history = np.zeros((P, M), dtype=np.complex128)
    frames = x_c[: num_frames * M].reshape(num_frames, M)
    out = np.zeros((num_frames, M), dtype=np.complex128)

    for m in range(num_frames):
        if P > 1:
            history[1:, :] = history[:-1, :]
        history[0, :] = frames[m, :]
        v = np.sum(h_poly * history, axis=0)
        # Standard forward FFT: exp(-j*2*pi*k*q/M)
        out[m, :] = np.fft.fft(v)

    return out


def run_direct_form_filter_bank(
    x: np.ndarray,
    cfg: ChannelizerConfig,
    h: np.ndarray | None = None,
) -> np.ndarray:
    """Direct-form modulated FIR analysis filter bank (independent cross-check).

    Evaluates directly without polyphase decomposition or FFT:
        y_m[k] = sum_{l=0}^{L-1} h[l] * x[n_m - l] * exp(-j*2*pi*k*(n_m - l)/M)
    where n_m = m*M + (M - 1) and x[t] = 0 for t < 0.
    """
    M = cfg.num_channels
    P = cfg.taps_per_phase
    L = P * M
    x_c = np.asarray(x, dtype=np.complex128).ravel()
    num_frames = x_c.size // M
    if num_frames == 0:
        return np.zeros((0, M), dtype=np.complex128)

    if h is None:
        h = generate_prototype_float(cfg)
    h = np.asarray(h, dtype=np.float64).ravel()
    if h.size != L:
        raise ValueError(f"Expected prototype length {L}, got {h.size}")

    out = np.zeros((num_frames, M), dtype=np.complex128)
    l_idx = np.arange(L, dtype=np.int64)
    k_idx = np.arange(M, dtype=np.float64)[:, None]  # (M, 1)

    for m in range(num_frames):
        n_m = m * M + (M - 1)
        t = n_m - l_idx  # sample indices
        valid = t >= 0
        x_seg = np.zeros(L, dtype=np.complex128)
        x_seg[valid] = x_c[t[valid]]
        hx = h * x_seg
        # Modulate each tap by exp(-j*2*pi*k*t/M)
        phase = (-2.0 * np.pi / float(M)) * (k_idx * t[None, :].astype(np.float64))
        osc = np.exp(1j * phase)
        out[m, :] = osc @ hx

    return out
