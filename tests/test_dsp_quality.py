"""Verify DSP quality metrics meet predefined thresholds in channelizer_config.json."""

from __future__ import annotations

from model.config import load_config
from model.metrics import (
    compute_fixed_vs_float_metrics,
    compute_multitone_test_metrics,
    compute_prototype_response,
)


def test_prototype_response_meets_thresholds() -> None:
    cfg = load_config()
    th = cfg.dsp_thresholds
    resp = compute_prototype_response(cfg)

    assert abs(float(resp["dc_gain"]) - 1.0) < 1e-12
    assert float(resp["passband_droop_db"]) <= th["max_passband_droop_db"]
    assert float(resp["adjacent_band_rejection_db"]) >= th["min_adjacent_band_rejection_db"]
    assert float(resp["adjacent_center_rejection_db"]) >= th["min_adjacent_center_rejection_db"]
    assert float(resp["stopband_rejection_db"]) >= th["min_stopband_rejection_db"]
    # Half-channel crossover should sit near -6.02 dB
    assert -6.5 <= float(resp["edge_half_channel_db"]) <= -5.5


def test_fixed_vs_float_sqnr_and_error_meet_thresholds() -> None:
    cfg = load_config()
    th = cfg.dsp_thresholds
    m = compute_fixed_vs_float_metrics(cfg)

    assert m["sqnr_db"] >= th["min_fixed_vs_float_sqnr_db"]
    assert m["max_abs_err"] <= th["max_fixed_vs_float_abs_err"]
    assert m["pfb_sat_count"] == 0.0
    assert m["fft_sat_count"] == 0.0
    assert m["out_sat_count"] == 0.0


def test_multitone_active_vs_spur_margin() -> None:
    cfg = load_config()
    mt = compute_multitone_test_metrics(cfg)
    assert float(mt["active_vs_spur_margin_db"]) >= 60.0
