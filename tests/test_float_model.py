"""Floating-point PFB+FFT tests including direct-form cross-check and 64-channel sweep."""

from __future__ import annotations

import numpy as np
import pytest

from model.coefficients import generate_prototype_float
from model.config import bin_to_freq_hz, load_config
from model.float_model import run_direct_form_filter_bank, run_float_pfb_channelizer


def test_pfb_matches_direct_form_small_vectors() -> None:
    cfg = load_config()
    M = cfg.num_channels
    rng = np.random.default_rng(cfg.seed)

    # 1. Single impulse at n=0
    x_imp0 = np.zeros(4 * M, dtype=np.complex128)
    x_imp0[0] = 1.0
    assert np.allclose(
        run_float_pfb_channelizer(x_imp0, cfg),
        run_direct_form_filter_bank(x_imp0, cfg),
        atol=1e-13,
    )

    # 2. Asymmetric impulse at n=17 (checks phase ordering & FFT sign!)
    x_imp17 = np.zeros(4 * M, dtype=np.complex128)
    x_imp17[17] = 0.7 - 0.3j
    assert np.allclose(
        run_float_pfb_channelizer(x_imp17, cfg),
        run_direct_form_filter_bank(x_imp17, cfg),
        atol=1e-13,
    )

    # 3. Complex tone on positive & negative frequency bins
    n = np.arange(5 * M, dtype=np.float64)
    x_tone = (
        0.5 * np.exp(1j * 2.0 * np.pi * 7.0 * n / M)
        + 0.4 * np.exp(-1j * 2.0 * np.pi * 11.0 * n / M)
    )
    assert np.allclose(
        run_float_pfb_channelizer(x_tone, cfg),
        run_direct_form_filter_bank(x_tone, cfg),
        atol=1e-13,
    )

    # 4. Random complex IQ
    x_rand = rng.standard_normal(5 * M) + 1j * rng.standard_normal(5 * M)
    assert np.allclose(
        run_float_pfb_channelizer(x_rand, cfg),
        run_direct_form_filter_bank(x_rand, cfg),
        atol=1e-13,
    )

    # 5. Asymmetric prototype filter catches hidden reversal bugs masked by symmetry
    h_asym = np.linspace(0.001, 0.005, cfg.total_taps)
    h_asym /= np.sum(h_asym)
    assert np.allclose(
        run_float_pfb_channelizer(x_rand, cfg, h=h_asym),
        run_direct_form_filter_bank(x_rand, cfg, h=h_asym),
        atol=1e-13,
    )


def test_zero_input() -> None:
    cfg = load_config()
    x = np.zeros(10 * cfg.num_channels, dtype=np.complex128)
    y = run_float_pfb_channelizer(x, cfg)
    assert y.shape == (10, cfg.num_channels)
    assert np.all(y == 0.0)


def test_impulse_response_magnitude_and_phase() -> None:
    cfg = load_config()
    h = generate_prototype_float(cfg)
    M = cfg.num_channels
    P = cfg.taps_per_phase
    x = np.zeros(P * M, dtype=np.complex128)
    x[0] = 1.0  # appears at phase q=0 of frame m=0, delay p=m
    y = run_float_pfb_channelizer(x, cfg)
    for m in range(P):
        expected_val = h[m * M + (M - 1)]
        # Because v[q]=0 for q!=0, every FFT bin equals expected_val (pure real, zero phase!)
        assert np.allclose(y[m, :], expected_val, atol=1e-14)


@pytest.mark.parametrize("fs_hz", [64e6, 122.88e6, 200e6])
def test_configurable_sample_rate_and_bin_mapping(fs_hz: float) -> None:
    cfg = load_config(sample_rate_hz=fs_hz)
    M = cfg.num_channels
    n = np.arange(10 * M, dtype=np.float64)

    # Check positive bin 12 and negative bin 50 (-14*fs/64)
    for target_bin in (12, 32, 50):
        f_hz = bin_to_freq_hz(target_bin, fs_hz, M)
        x = 0.8 * np.exp(1j * 2.0 * np.pi * f_hz * n / fs_hz)
        y = run_float_pfb_channelizer(x, cfg)
        ss = y[-1]
        assert int(np.argmax(np.abs(ss))) == target_bin
        assert abs(abs(ss[target_bin]) - 0.8) < 1e-3


def test_tone_on_channel_boundary_splits_equally() -> None:
    cfg = load_config()
    M = cfg.num_channels
    n = np.arange(12 * M, dtype=np.float64)
    f_edge = 10.5 * cfg.channel_spacing_hz
    x = 0.8 * np.exp(1j * 2.0 * np.pi * f_edge * n / cfg.sample_rate_hz)
    y = run_float_pfb_channelizer(x, cfg)[-1]

    mag10 = abs(y[10])
    mag11 = abs(y[11])
    # Crossover is ~ -6.02 dB (0.5x amplitude) on both adjacent bins
    assert abs(mag10 - mag11) < 1e-3
    assert abs((mag10 / 0.8) - 0.5) < 0.02
    others = np.delete(np.abs(y), [10, 11])
    assert np.max(others) < 0.01


def test_multitone_and_near_fullscale() -> None:
    cfg = load_config()
    M = cfg.num_channels
    n = np.arange(12 * M, dtype=np.float64)
    tones = [(0, 0.14), (5, 0.18), (19, 0.12), (32, 0.10), (45, 0.16), (61, 0.15)]
    x = np.zeros_like(n, dtype=np.complex128)
    for b, a in tones:
        f = bin_to_freq_hz(b, cfg.sample_rate_hz, M)
        x += a * np.exp(1j * 2.0 * np.pi * f * n / cfg.sample_rate_hz)
    y = run_float_pfb_channelizer(x, cfg)[-1]
    for b, a in tones:
        assert abs(abs(y[b]) - a) < 5e-4
    inactive = [k for k in range(M) if k not in {b for b, _ in tones}]
    assert np.max(np.abs(y[inactive])) < 1e-3

    # Near full-scale tone on bin 17
    x_fs = 0.999 * np.exp(1j * 2.0 * np.pi * bin_to_freq_hz(17, cfg.sample_rate_hz, M) * n / cfg.sample_rate_hz)
    y_fs = run_float_pfb_channelizer(x_fs, cfg)[-1]
    assert int(np.argmax(np.abs(y_fs))) == 17
    assert abs(abs(y_fs[17]) - 0.999) < 1e-3


def test_sweep_all_64_channel_centers() -> None:
    cfg = load_config()
    M = cfg.num_channels
    n = np.arange(cfg.taps_per_phase * M, dtype=np.float64)
    for k in range(M):
        f = bin_to_freq_hz(k, cfg.sample_rate_hz, M)
        x = 0.75 * np.exp(1j * 2.0 * np.pi * f * n / cfg.sample_rate_hz)
        y = run_float_pfb_channelizer(x, cfg)[-1]
        mags = np.abs(y)
        assert int(np.argmax(mags)) == k, f"Wrong peak bin for k={k}"
        # Unity gain within 0.01 dB
        gain_err_db = 20.0 * np.log10(mags[k] / 0.75)
        assert abs(gain_err_db) < 0.01
        # Worst leakage into any other channel < -70 dB relative to target
        others = np.delete(mags, k)
        rej_db = 20.0 * np.log10(mags[k] / max(float(np.max(others)), 1e-12))
        assert rej_db > 70.0, f"Low rejection {rej_db:.2f} dB at k={k}"


def test_incomplete_trailing_frame_discarded() -> None:
    cfg = load_config()
    M = cfg.num_channels
    rng = np.random.default_rng(cfg.seed)
    x = rng.standard_normal(3 * M + 27) + 1j * rng.standard_normal(3 * M + 27)
    y = run_float_pfb_channelizer(x, cfg)
    assert y.shape == (3, M)
    assert np.allclose(y, run_float_pfb_channelizer(x[: 3 * M], cfg))
