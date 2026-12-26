"""Configuration loader and frequency/bin mapping helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "channelizer_config.json"


@dataclass(frozen=True)
class ChannelizerConfig:
    name: str
    version: str
    num_channels: int
    taps_per_phase: int
    decimation: int
    sample_rate_hz: float
    cutoff_norm: float
    kaiser_beta: float
    unity_dc_gain: bool
    input_width: int
    input_frac_bits: int
    coeff_scale_factor: int
    coeff_width: int
    coeff_frac_bits: int
    pfb_acc_width: int
    pfb_out_width: int
    pfb_out_frac_bits: int
    twiddle_width: int
    twiddle_frac_bits: int
    fft_internal_width: int
    fft_internal_frac_bits: int
    fft_mult_width: int
    fft_stage_shift: int
    output_width: int
    output_frac_bits: int
    rounding: str
    saturation: str
    valid_after_reset_frames: int
    seed: int
    dsp_thresholds: Dict[str, float]
    raw: Dict[str, Any]

    @property
    def total_taps(self) -> int:
        return self.num_channels * self.taps_per_phase

    @property
    def num_fft_stages(self) -> int:
        stages = 0
        n = self.num_channels
        while n > 1:
            if n % 2 != 0:
                raise ValueError(f"num_channels must be a power of 2, got {self.num_channels}")
            n //= 2
            stages += 1
        return stages

    @property
    def channel_spacing_hz(self) -> float:
        return self.sample_rate_hz / self.num_channels


def load_config(path: Path | str | None = None, sample_rate_hz: float | None = None) -> ChannelizerConfig:
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    pf = raw["prototype_filter"]
    fx = raw["fixed_point"]
    fs = float(sample_rate_hz) if sample_rate_hz is not None else float(raw["sample_rate_hz"])

    cfg = ChannelizerConfig(
        name=raw["name"],
        version=raw["version"],
        num_channels=int(raw["num_channels"]),
        taps_per_phase=int(raw["taps_per_phase"]),
        decimation=int(raw["decimation"]),
        sample_rate_hz=fs,
        cutoff_norm=float(pf["cutoff_norm_cycles_per_sample"]),
        kaiser_beta=float(pf["kaiser_beta"]),
        unity_dc_gain=bool(pf["unity_dc_gain"]),
        input_width=int(fx["input_width"]),
        input_frac_bits=int(fx["input_frac_bits"]),
        coeff_scale_factor=int(fx["coeff_scale_factor"]),
        coeff_width=int(fx["coeff_width"]),
        coeff_frac_bits=int(fx["coeff_frac_bits"]),
        pfb_acc_width=int(fx["pfb_acc_width"]),
        pfb_out_width=int(fx["pfb_out_width"]),
        pfb_out_frac_bits=int(fx["pfb_out_frac_bits"]),
        twiddle_width=int(fx["twiddle_width"]),
        twiddle_frac_bits=int(fx["twiddle_frac_bits"]),
        fft_internal_width=int(fx["fft_internal_width"]),
        fft_internal_frac_bits=int(fx["fft_internal_frac_bits"]),
        fft_mult_width=int(fx["fft_mult_width"]),
        fft_stage_shift=int(fx["fft_stage_shift"]),
        output_width=int(fx["output_width"]),
        output_frac_bits=int(fx["output_frac_bits"]),
        rounding=str(fx["rounding"]),
        saturation=str(fx["saturation"]),
        valid_after_reset_frames=int(raw["warmup"]["valid_after_reset_frames"]),
        seed=int(raw["seed"]),
        dsp_thresholds={k: float(v) for k, v in raw["dsp_thresholds"].items()},
        raw=raw,
    )

    if cfg.decimation != cfg.num_channels:
        raise ValueError("Phase 1 requires critical decimation (decimation == num_channels)")
    _ = cfg.num_fft_stages
    return cfg


def bin_to_freq_hz(bin_idx: int, sample_rate_hz: float, num_channels: int = 64) -> float:
    """Map natural-order FFT bin k in [0, M-1] to signed baseband frequency in [-fs/2, +fs/2)."""
    k = int(bin_idx) % num_channels
    half = num_channels // 2
    signed_k = k if k < half else k - num_channels
    return signed_k * (float(sample_rate_hz) / float(num_channels))


def freq_hz_to_bin(freq_hz: float, sample_rate_hz: float, num_channels: int = 64) -> int:
    """Return nearest natural-order FFT bin k in [0, M-1] for a given frequency in Hz."""
    norm = (float(freq_hz) / float(sample_rate_hz)) * num_channels
    return int(round(norm)) % num_channels
