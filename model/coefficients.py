"""Deterministic generation of prototype filter coefficients and FFT twiddle tables."""

from __future__ import annotations

import hashlib
import json
from typing import Dict, Tuple

import numpy as np

from .config import ChannelizerConfig


def _sat_signed_np(arr: np.ndarray, bits: int) -> np.ndarray:
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    return np.clip(arr, lo, hi).astype(np.int64)


def generate_prototype_float(cfg: ChannelizerConfig) -> np.ndarray:
    """Design deterministic linear-phase Kaiser-windowed sinc prototype filter.

    Parameters match `channelizer_config.json`:
      - length L = num_channels * taps_per_phase (512)
      - normalized cutoff fc = cutoff_norm cycles/sample (default 0.5 / 64)
      - Kaiser beta (default 6.5)
      - Normalized so sum(h) == 1.0 when unity_dc_gain is True.
    """
    length = cfg.total_taps
    n = np.arange(length, dtype=np.float64)
    center = 0.5 * (length - 1)
    # Use numpy sinc: np.sinc(u) = sin(pi*u)/(pi*u)
    ideal = 2.0 * cfg.cutoff_norm * np.sinc(2.0 * cfg.cutoff_norm * (n - center))
    window = np.kaiser(length, cfg.kaiser_beta)
    h = ideal * window
    if cfg.unity_dc_gain:
        h = h / np.sum(h)
    return h


def generate_prototype_fixed(cfg: ChannelizerConfig) -> np.ndarray:
    """Quantize scaled prototype coefficients g[l] = coeff_scale_factor * h[l].

    Stored as signed `coeff_width`-bit integers in Q(width-frac).frac format
    (default: Q2.14, scale factor M=64 so per-phase sum ~ 1.0 * 2^14).
    Uses deterministic round-half-to-even (np.rint) and two's-complement clip.
    """
    h = generate_prototype_float(cfg)
    scaled = h * float(cfg.coeff_scale_factor) * float(1 << cfg.coeff_frac_bits)
    q = np.rint(scaled).astype(np.int64)
    return _sat_signed_np(q, cfg.coeff_width)


def generate_twiddles_float(cfg: ChannelizerConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Return forward FFT twiddle factors W_M^k = exp(-j*2*pi*k/M) for k = 0 .. M/2 - 1."""
    half = cfg.num_channels // 2
    k = np.arange(half, dtype=np.float64)
    angle = -2.0 * np.pi * k / float(cfg.num_channels)
    return np.cos(angle), np.sin(angle)


def generate_twiddles_fixed(cfg: ChannelizerConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize forward FFT twiddles W_M^k for k=0..M/2-1 to signed Q1.15 (default)."""
    wr_f, wi_f = generate_twiddles_float(cfg)
    scale = float(1 << cfg.twiddle_frac_bits)
    wr = _sat_signed_np(np.rint(wr_f * scale).astype(np.int64), cfg.twiddle_width)
    wi = _sat_signed_np(np.rint(wi_f * scale).astype(np.int64), cfg.twiddle_width)
    return wr, wi


def generate_all_tables(cfg: ChannelizerConfig) -> Dict[str, object]:
    """Generate complete deterministic table dictionary with SHA-256 checksum."""
    h_float = generate_prototype_float(cfg)
    h_fixed = generate_prototype_fixed(cfg)
    wr_fixed, wi_fixed = generate_twiddles_fixed(cfg)

    payload = {
        "num_channels": cfg.num_channels,
        "taps_per_phase": cfg.taps_per_phase,
        "total_taps": cfg.total_taps,
        "coeff_scale_factor": cfg.coeff_scale_factor,
        "coeff_width": cfg.coeff_width,
        "coeff_frac_bits": cfg.coeff_frac_bits,
        "twiddle_width": cfg.twiddle_width,
        "twiddle_frac_bits": cfg.twiddle_frac_bits,
        "prototype_fixed": [int(x) for x in h_fixed.tolist()],
        "twiddle_re_fixed": [int(x) for x in wr_fixed.tolist()],
        "twiddle_im_fixed": [int(x) for x in wi_fixed.tolist()],
        "prototype_float_sum": float(np.sum(h_float)),
        "prototype_float_abs_sum": float(np.sum(np.abs(h_float))),
        "prototype_fixed_max_abs": int(np.max(np.abs(h_fixed))),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload
