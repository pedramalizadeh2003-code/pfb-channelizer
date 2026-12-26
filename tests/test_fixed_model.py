"""Fixed-point reference model tests: rounding, saturation, all stimuli, and 64-ch sweep."""

from __future__ import annotations

import numpy as np

from model.config import bin_to_freq_hz, load_config
from model.fixed_model import round_shift_right_even, run_fixed_pfb_channelizer, sat_signed
from model.float_model import run_float_pfb_channelizer
from model.vectors import build_rtl_test_scenarios, make_tone, quantize_iq


def test_round_shift_right_even_exact_cases() -> None:
    # Shift by 1: ties go to even
    assert round_shift_right_even(1, 1) == 0    # +0.5 -> 0 (even)
    assert round_shift_right_even(3, 1) == 2    # +1.5 -> 2 (even)
    assert round_shift_right_even(5, 1) == 2    # +2.5 -> 2 (even)
    assert round_shift_right_even(7, 1) == 4    # +3.5 -> 4 (even)
    assert round_shift_right_even(-1, 1) == 0   # -0.5 -> 0 (even)
    assert round_shift_right_even(-3, 1) == -2  # -1.5 -> -2 (even)
    assert round_shift_right_even(-5, 1) == -2  # -2.5 -> -2 (even)
    assert round_shift_right_even(-7, 1) == -4  # -3.5 -> -4 (even)
    # Shift by 2
    assert round_shift_right_even(5, 2) == 1    # +1.25 -> 1
    assert round_shift_right_even(6, 2) == 2    # +1.50 -> 2 (even)
    assert round_shift_right_even(7, 2) == 2    # +1.75 -> 2
    assert round_shift_right_even(10, 2) == 2   # +2.50 -> 2 (even)
    assert round_shift_right_even(-5, 2) == -1  # -1.25 -> -1
    assert round_shift_right_even(-6, 2) == -2  # -1.50 -> -2 (even)
    assert round_shift_right_even(-7, 2) == -2  # -1.75 -> -2
    assert round_shift_right_even(-10, 2) == -2 # -2.50 -> -2 (even)


def test_sat_signed_boundaries() -> None:
    assert sat_signed(32767, 16) == (32767, False)
    assert sat_signed(32768, 16) == (32767, True)
    assert sat_signed(-32768, 16) == (-32768, False)
    assert sat_signed(-32769, 16) == (-32768, True)
    assert sat_signed(131071, 18) == (131071, False)
    assert sat_signed(131072, 18) == (131071, True)
    assert sat_signed(-131072, 18) == (-131072, False)
    assert sat_signed(-131073, 18) == (-131072, True)


def test_fixed_model_all_rtl_scenarios_well_behaved() -> None:
    cfg = load_config()
    scale = float(1 << cfg.input_frac_bits)
    sat_total = 0

    for sc in build_rtl_test_scenarios(cfg):
        ii = sc["in_i"]
        iq = sc["in_q"]
        res = run_fixed_pfb_channelizer(ii, iq, cfg)
        assert res.out_i.shape == (len(ii) // cfg.num_channels, cfg.num_channels)
        assert res.out_q.shape == res.out_i.shape
        assert res.stats.pfb_acc_max_abs < (1 << (cfg.pfb_acc_width - 1))
        assert res.stats.fft_mult_max_abs < (1 << (cfg.fft_mult_width - 1))
        sat_total += res.stats.out_sat_count

        # For non-saturating scenarios, verify tight agreement with float model
        if res.stats.out_sat_count == 0 and res.stats.fft_sat_count == 0 and res.stats.pfb_sat_count == 0:
            x_f = (ii.astype(np.float64) + 1j * iq.astype(np.float64)) / scale
            yf = run_float_pfb_channelizer(x_f, cfg)
            yfx = res.as_complex_float(cfg.output_frac_bits)
            max_err = float(np.max(np.abs(yfx - yf)))
            assert max_err < cfg.dsp_thresholds["max_fixed_vs_float_abs_err"], (
                f"Scenario {sc['name']} max_err={max_err}"
            )

    # Confirm our saturation boundary scenarios truly exercised saturation
    assert sat_total > 0


def test_fixed_model_sweep_all_64_channels() -> None:
    cfg = load_config()
    M = cfg.num_channels
    for k in range(M):
        f = bin_to_freq_hz(k, cfg.sample_rate_hz, M)
        x = make_tone(cfg, f, num_frames=cfg.taps_per_phase, amplitude=0.8)
        ii, iq = quantize_iq(x, cfg)
        res = run_fixed_pfb_channelizer(ii, iq, cfg)
        y = res.as_complex_float(cfg.output_frac_bits)[-1]
        mags = np.abs(y)
        assert int(np.argmax(mags)) == k
        others = np.delete(mags, k)
        rej_db = 20.0 * np.log10(mags[k] / max(float(np.max(others)), 1e-12))
        assert rej_db > 65.0, f"Low fixed-point rejection {rej_db:.2f} dB at k={k}"


def test_fixed_model_warmup_and_reset_semantics() -> None:
    cfg = load_config()
    M = cfg.num_channels
    # Feeding trailing partial frame produces same outputs as complete frames only
    x = make_tone(cfg, bin_to_freq_hz(14, cfg.sample_rate_hz, M), num_frames=10, amplitude=0.7)
    ii, iq = quantize_iq(x, cfg)
    res_full = run_fixed_pfb_channelizer(ii, iq, cfg)
    res_part = run_fixed_pfb_channelizer(np.concatenate([ii, ii[:37]]), np.concatenate([iq, iq[:37]]), cfg)
    assert np.array_equal(res_full.out_i, res_part.out_i)
    assert np.array_equal(res_full.out_q, res_part.out_q)

    # After reset, steady-state frame (index 7 = 8th frame) matches frame index 9 closely
    y = res_full.as_complex_float(cfg.output_frac_bits)
    assert np.max(np.abs(y[cfg.valid_after_reset_frames - 1] - y[-1])) < 5e-4
