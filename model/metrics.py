"""DSP quality measurements: frequency response, droop, adjacent rejection, SQNR."""

from __future__ import annotations

from typing import Dict

import numpy as np

from .coefficients import generate_prototype_float
from .config import ChannelizerConfig, bin_to_freq_hz
from .fixed_model import run_fixed_pfb_channelizer
from .float_model import run_float_pfb_channelizer


def compute_prototype_response(cfg: ChannelizerConfig, nfft: int = 16384) -> Dict[str, np.ndarray | float]:
    """Compute fine frequency response of prototype filter (normalized to DC = 0 dB)."""
    h = generate_prototype_float(cfg)
    H = np.fft.fftshift(np.fft.fft(h, nfft))
    freqs_norm = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0))  # cycles/sample in [-0.5, 0.5)
    dc_gain = float(np.abs(np.sum(h)))
    mag = np.abs(H) / dc_gain
    mag_db = 20.0 * np.log10(np.maximum(mag, 1e-12))

    # Channel spacing is 1/M cycles/sample; passband edge defined by config
    ch_bw = 1.0 / float(cfg.num_channels)
    pb_edge = cfg.dsp_thresholds["passband_edge_frac_of_channel"] * ch_bw
    adj_hw = cfg.dsp_thresholds["adjacent_band_half_width_frac"] * ch_bw
    sb_start = 1.0 * ch_bw

    pb_mask = np.abs(freqs_norm) <= pb_edge
    # Adjacent channel passband: centered at +/- 1/M with +/- adj_hw (default +/-0.25 ch -> [0.75, 1.25] ch)
    adj_mask = np.abs(np.abs(freqs_norm) - ch_bw) <= adj_hw
    # Adjacent channel center: exactly +/- 1/M
    adj_center_idx = int(np.argmin(np.abs(freqs_norm - ch_bw)))
    # Full stopband: beyond 1.0 * ch_bw
    sb_mask = np.abs(freqs_norm) >= sb_start

    passband_droop_db = float(-np.min(mag_db[pb_mask]))
    adj_band_rejection_db = float(-np.max(mag_db[adj_mask]))
    adj_center_rejection_db = float(-mag_db[adj_center_idx])
    stopband_rejection_db = float(-np.max(mag_db[sb_mask]))
    edge_half_ch_db = float(mag_db[np.argmin(np.abs(freqs_norm - 0.5 * ch_bw))])

    return {
        "freqs_norm": freqs_norm,
        "freqs_hz": freqs_norm * cfg.sample_rate_hz,
        "mag_db": mag_db,
        "dc_gain": dc_gain,
        "passband_edge_hz": pb_edge * cfg.sample_rate_hz,
        "passband_droop_db": passband_droop_db,
        "edge_half_channel_db": edge_half_ch_db,
        "adjacent_band_rejection_db": adj_band_rejection_db,
        "adjacent_center_rejection_db": adj_center_rejection_db,
        "stopband_rejection_db": stopband_rejection_db,
        "stopband_start_hz": sb_start * cfg.sample_rate_hz,
    }


def compute_channel_response_sweep(
    cfg: ChannelizerConfig,
    target_bin: int = 5,
    num_points_per_channel: int = 16,
    span_channels: float = 4.0,
) -> Dict[str, np.ndarray | float]:
    """Measure end-to-end float channelizer response for a tone swept around `target_bin`."""
    M = cfg.num_channels
    P = cfg.taps_per_phase
    num_frames = P + 2  # steady-state frame is index P-1 or last frame
    n_samples = num_frames * M
    n = np.arange(n_samples, dtype=np.float64)

    offsets = np.linspace(-span_channels, span_channels, int(2 * span_channels * num_points_per_channel) + 1)
    center_freq = bin_to_freq_hz(target_bin, cfg.sample_rate_hz, M)
    freqs_hz = center_freq + offsets * cfg.channel_spacing_hz
    resp_db = np.zeros_like(offsets)

    for i, f in enumerate(freqs_hz):
        x = np.exp(1j * 2.0 * np.pi * f * n / cfg.sample_rate_hz)
        y = run_float_pfb_channelizer(x, cfg)
        amp = np.abs(y[-1, target_bin])
        resp_db[i] = 20.0 * np.log10(max(amp, 1e-12))

    # Normalize to center tone (offset == 0)
    center_idx = int(np.argmin(np.abs(offsets)))
    resp_norm_db = resp_db - resp_db[center_idx]
    return {
        "offsets_ch": offsets,
        "freqs_hz": freqs_hz,
        "resp_db": resp_db,
        "resp_norm_db": resp_norm_db,
    }


def compute_fixed_vs_float_metrics(cfg: ChannelizerConfig, num_frames: int = 24, amp: float = 0.85) -> Dict[str, float]:
    """Measure fixed-point vs float SQNR and max absolute error on deterministic random IQ."""
    rng = np.random.default_rng(cfg.seed)
    M = cfg.num_channels
    n_samples = num_frames * M
    scale = float(1 << cfg.input_frac_bits)

    # Complex random IQ inside unit disk / bounded amplitude
    xr = rng.uniform(-amp, amp, size=n_samples)
    xi = rng.uniform(-amp, amp, size=n_samples)
    in_i = np.clip(np.rint(xr * scale), -32768, 32767).astype(np.int16)
    in_q = np.clip(np.rint(xi * scale), -32768, 32767).astype(np.int16)
    x_float = (in_i.astype(np.float64) + 1j * in_q.astype(np.float64)) / scale

    y_float = run_float_pfb_channelizer(x_float, cfg)
    res_fixed = run_fixed_pfb_channelizer(in_i, in_q, cfg)
    y_fixed = res_fixed.as_complex_float(cfg.output_frac_bits)

    # Evaluate on steady-state frames (after warm-up P-1 frames)
    ss = slice(cfg.valid_after_reset_frames - 1, None)
    err = y_fixed[ss] - y_float[ss]
    sig_pow = float(np.mean(np.abs(y_float[ss]) ** 2))
    err_pow = float(np.mean(np.abs(err) ** 2))
    sqnr_db = 10.0 * np.log10(sig_pow / max(err_pow, 1e-24))
    max_abs_err = float(np.max(np.abs(err)))
    rms_err = float(np.sqrt(err_pow))

    return {
        "sqnr_db": sqnr_db,
        "max_abs_err": max_abs_err,
        "rms_err": rms_err,
        "pfb_acc_max_abs": float(res_fixed.stats.pfb_acc_max_abs),
        "pfb_sat_count": float(res_fixed.stats.pfb_sat_count),
        "fft_sat_count": float(res_fixed.stats.fft_sat_count),
        "out_sat_count": float(res_fixed.stats.out_sat_count),
    }


def compute_multitone_test_metrics(cfg: ChannelizerConfig) -> Dict[str, object]:
    """Run deterministic multi-tone test with positive, negative, DC, and off-center tones."""
    M = cfg.num_channels
    P = cfg.taps_per_phase
    num_frames = P + 6
    n = np.arange(num_frames * M, dtype=np.float64)
    scale = float(1 << cfg.input_frac_bits)

    # Bins: 0 (DC), 5 (+5), 19 (+19), 32 (-fs/2), 45 (-19), 61 (-3)
    tones = [
        (0, 0.14),
        (5, 0.18),
        (19, 0.12),
        (32, 0.10),
        (45, 0.16),
        (61, 0.15),
    ]
    x = np.zeros_like(n, dtype=np.complex128)
    for b, a in tones:
        f = bin_to_freq_hz(b, cfg.sample_rate_hz, M)
        x += a * np.exp(1j * 2.0 * np.pi * f * n / cfg.sample_rate_hz)

    in_i = np.clip(np.rint(x.real * scale), -32768, 32767).astype(np.int16)
    in_q = np.clip(np.rint(x.imag * scale), -32768, 32767).astype(np.int16)
    x_q = (in_i.astype(np.float64) + 1j * in_q.astype(np.float64)) / scale

    y_float = run_float_pfb_channelizer(x_q, cfg)
    res_fixed = run_fixed_pfb_channelizer(in_i, in_q, cfg)
    y_fixed = res_fixed.as_complex_float(cfg.output_frac_bits)

    # Average magnitude across steady-state frames for clean spectrum
    ss = slice(P - 1, None)
    mag_float_db = 20.0 * np.log10(np.maximum(np.mean(np.abs(y_float[ss]), axis=0), 1e-12))
    mag_fixed_db = 20.0 * np.log10(np.maximum(np.mean(np.abs(y_fixed[ss]), axis=0), 1e-12))

    # Active vs inactive leakage
    active_bins = {b for b, _ in tones}
    inactive_bins = [k for k in range(M) if k not in active_bins]
    min_active_db = float(min(mag_fixed_db[b] for b in active_bins))
    max_inactive_db = float(max(mag_fixed_db[k] for k in inactive_bins))

    return {
        "tones": tones,
        "mag_float_db": mag_float_db,
        "mag_fixed_db": mag_fixed_db,
        "active_vs_spur_margin_db": min_active_db - max_inactive_db,
        "min_active_db": min_active_db,
        "max_inactive_db": max_inactive_db,
    }
