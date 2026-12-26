#!/usr/bin/env python3
"""Compute DSP quality metrics and generate frequency-response & multi-tone plots."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.config import bin_to_freq_hz, load_config
from model.metrics import (
    compute_channel_response_sweep,
    compute_fixed_vs_float_metrics,
    compute_multitone_test_metrics,
    compute_prototype_response,
)


def main() -> int:
    cfg = load_config()
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    proto = compute_prototype_response(cfg)
    sweep = compute_channel_response_sweep(cfg, target_bin=5, num_points_per_channel=16, span_channels=3.0)
    fx_vs_fl = compute_fixed_vs_float_metrics(cfg)
    mt = compute_multitone_test_metrics(cfg)

    fs_mhz = cfg.sample_rate_hz / 1e6
    ch_mhz = cfg.channel_spacing_hz / 1e6

    # Plot 1: Frequency response (prototype + end-to-end channel sweep)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)

    fn_ch = proto["freqs_norm"] * cfg.num_channels  # normalized to channel spacing
    mask_wide = np.abs(fn_ch) <= 4.0
    axes[0].plot(fn_ch[mask_wide], proto["mag_db"][mask_wide], color="#1f77b4", lw=1.8, label="Prototype FIR (512 taps)")
    axes[0].plot(sweep["offsets_ch"], sweep["resp_norm_db"], "--", color="#d62728", lw=1.4, label="End-to-end PFB+FFT (bin 5)")
    axes[0].axvline(0.5, color="#555", ls=":", lw=1.0, label="Channel boundary (±0.5 ch)")
    axes[0].axvline(-0.5, color="#555", ls=":", lw=1.0)
    axes[0].axhline(-6.02, color="#2ca02c", ls=":", lw=0.9, label="-6.02 dB crossover")
    axes[0].axhline(-75.0, color="#9467bd", ls="--", lw=0.9, alpha=0.8, label="-75 dB ref")
    axes[0].set_title(f"Channelizer Frequency Response (M={cfg.num_channels}, P={cfg.taps_per_phase}, fs={fs_mhz:.1f} MHz)")
    axes[0].set_xlabel("Frequency Offset from Channel Center (channels)")
    axes[0].set_ylabel("Normalized Magnitude (dB)")
    axes[0].set_xlim(-4.0, 4.0)
    axes[0].set_ylim(-105, 5)
    axes[0].grid(True, alpha=0.35)
    axes[0].legend(fontsize=8, loc="upper right")

    mask_pb = np.abs(fn_ch) <= 1.2
    axes[1].plot(fn_ch[mask_pb], proto["mag_db"][mask_pb], color="#1f77b4", lw=2.0, label="Prototype FIR")
    axes[1].axvspan(-0.35, 0.35, color="#2ca02c", alpha=0.12, label=f"Passband (±0.35 ch, droop {proto['passband_droop_db']:.2f} dB)")
    axes[1].axvspan(0.75, 1.20, color="#ff7f0e", alpha=0.12, label=f"Adj band (≥{proto['adjacent_band_rejection_db']:.1f} dB rej)")
    axes[1].axvspan(-1.20, -0.75, color="#ff7f0e", alpha=0.12)
    axes[1].axvline(0.5, color="#555", ls=":", lw=1.0)
    axes[1].axvline(-0.5, color="#555", ls=":", lw=1.0)
    axes[1].set_title("Passband Droop & Transition Band Zoom")
    axes[1].set_xlabel(f"Offset (channels; 1 ch = {ch_mhz:.3f} MHz)")
    axes[1].set_ylabel("Normalized Magnitude (dB)")
    axes[1].set_xlim(-1.2, 1.2)
    axes[1].set_ylim(-85, 3)
    axes[1].grid(True, alpha=0.35)
    axes[1].legend(fontsize=8, loc="lower center")

    freq_plot_path = reports_dir / "frequency_response.png"
    fig.savefig(freq_plot_path, dpi=150)
    plt.close(fig)

    # Plot 2: Multi-tone channelizer output (64 bins ordered by signed baseband frequency)
    bins = np.arange(cfg.num_channels)
    freqs_mhz = np.array([bin_to_freq_hz(k, cfg.sample_rate_hz, cfg.num_channels) / 1e6 for k in bins])
    order = np.argsort(freqs_mhz)
    f_sorted = freqs_mhz[order]
    fl_sorted = mt["mag_float_db"][order]
    fx_sorted = mt["mag_fixed_db"][order]

    fig, ax = plt.subplots(figsize=(11.5, 4.8), constrained_layout=True)
    width = 0.38 * ch_mhz
    ax.bar(f_sorted - width / 2, fl_sorted + 100.0, width=width, bottom=-100.0, color="#1f77b4", alpha=0.85, label="Float64 PFB+FFT")
    ax.bar(f_sorted + width / 2, fx_sorted + 100.0, width=width, bottom=-100.0, color="#ff7f0e", alpha=0.85, label="Fixed-Point (Bit-Exact RTL)")

    for b, a in mt["tones"]:
        fb = bin_to_freq_hz(b, cfg.sample_rate_hz, cfg.num_channels) / 1e6
        expected_db = 20.0 * np.log10(a)
        ax.annotate(f"bin {b}", xy=(fb, expected_db + 1.0), ha="center", va="bottom", fontsize=7.5, color="#222")

    ax.axhline(mt["max_inactive_db"], color="#d62728", ls="--", lw=1.0,
               label=f"Worst inactive bin: {mt['max_inactive_db']:.1f} dBFS (margin {mt['active_vs_spur_margin_db']:.1f} dB)")
    ax.set_title(f"Multi-Tone Output Across 64 Channels (Ordered by Signed Frequency, fs={fs_mhz:.1f} MHz)")
    ax.set_xlabel("Channel Center Frequency (MHz)")
    ax.set_ylabel("Output Magnitude (dBFS)")
    ax.set_xlim(-fs_mhz / 2 - ch_mhz, fs_mhz / 2)
    ax.set_ylim(-100, -4)
    ax.grid(True, axis="y", alpha=0.35)
    ax.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=True)

    mt_plot_path = reports_dir / "multitone_output.png"
    fig.savefig(mt_plot_path, dpi=150)
    plt.close(fig)

    metrics = {
        "config": {
            "num_channels": cfg.num_channels,
            "taps_per_phase": cfg.taps_per_phase,
            "total_taps": cfg.total_taps,
            "sample_rate_hz": cfg.sample_rate_hz,
            "channel_spacing_hz": cfg.channel_spacing_hz,
            "kaiser_beta": cfg.kaiser_beta,
            "cutoff_norm_cycles_per_sample": cfg.cutoff_norm,
        },
        "normalization": "prototype sum(h)=1.0; frequency response normalized to DC=0 dB; multi-tone dBFS relative to full-scale 1.0 (32768)",
        "thresholds": cfg.dsp_thresholds,
        "prototype_metrics": {
            "dc_gain": float(proto["dc_gain"]),
            "passband_edge_hz": float(proto["passband_edge_hz"]),
            "passband_droop_db": float(proto["passband_droop_db"]),
            "edge_half_channel_db": float(proto["edge_half_channel_db"]),
            "adjacent_band_rejection_db": float(proto["adjacent_band_rejection_db"]),
            "adjacent_center_rejection_db": float(proto["adjacent_center_rejection_db"]),
            "stopband_rejection_db": float(proto["stopband_rejection_db"]),
        },
        "fixed_vs_float": fx_vs_fl,
        "multitone": {
            "tones": [{"bin": b, "freq_hz": bin_to_freq_hz(b, cfg.sample_rate_hz, cfg.num_channels), "amp": a} for b, a in mt["tones"]],
            "min_active_db": float(mt["min_active_db"]),
            "max_inactive_db": float(mt["max_inactive_db"]),
            "active_vs_spur_margin_db": float(mt["active_vs_spur_margin_db"]),
        },
        "plots": {
            "frequency_response": str(freq_plot_path.relative_to(ROOT)).replace("\\", "/"),
            "multitone_output": str(mt_plot_path.relative_to(ROOT)).replace("\\", "/"),
        },
    }

    metrics_path = reports_dir / "dsp_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    print(f"Saved {metrics_path.relative_to(ROOT)}")
    print(f"Saved {freq_plot_path.relative_to(ROOT)}")
    print(f"Saved {mt_plot_path.relative_to(ROOT)}")
    print(json.dumps(metrics["prototype_metrics"], indent=2))
    print(json.dumps(metrics["fixed_vs_float"], indent=2))
    print(f"Multi-tone margin: {mt['active_vs_spur_margin_db']:.2f} dB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
