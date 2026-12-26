"""Deterministic stimulus generators and VHDL testbench vector writers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .config import ChannelizerConfig, bin_to_freq_hz
from .fixed_model import run_fixed_pfb_channelizer


def quantize_iq(x: np.ndarray, cfg: ChannelizerConfig) -> Tuple[np.ndarray, np.ndarray]:
    scale = float(1 << cfg.input_frac_bits)
    lo = -(1 << (cfg.input_width - 1))
    hi = (1 << (cfg.input_width - 1)) - 1
    in_i = np.clip(np.rint(x.real * scale), lo, hi).astype(np.int16)
    in_q = np.clip(np.rint(x.imag * scale), lo, hi).astype(np.int16)
    return in_i, in_q


def make_tone(
    cfg: ChannelizerConfig,
    freq_hz: float,
    num_frames: int,
    amplitude: float = 0.8,
    phase_rad: float = 0.0,
) -> np.ndarray:
    n = np.arange(num_frames * cfg.num_channels, dtype=np.float64)
    return amplitude * np.exp(1j * (2.0 * np.pi * freq_hz * n / cfg.sample_rate_hz + phase_rad))


def build_rtl_test_scenarios(cfg: ChannelizerConfig) -> List[Dict[str, object]]:
    """Build comprehensive deterministic scenarios for GHDL bit-exact verification.

    Includes:
      - zero
      - impulse (single sample +32767 and negative -32768)
      - positive channel center tone (bin 7)
      - negative channel center tone (bin 53 = -11*fs/64)
      - Nyquist tone (bin 32 = -fs/2)
      - channel-boundary tone (bin 10.5)
      - multi-tone simultaneous
      - near full-scale DC & tone (triggers/exercises near-saturation limits)
      - extreme saturation boundary vector (alternating full-scale -32768/+32767 aligned to force sat)
      - rounding-tie stress vector (small odd values & +/-1 LSB patterns)
      - fixed-seed random IQ
      - reset-mid-frame check (separate scenario driven by testbench)
    """
    M = cfg.num_channels
    P = cfg.taps_per_phase
    rng = np.random.default_rng(cfg.seed)
    scenarios: List[Dict[str, object]] = []

    def add(name: str, ii: np.ndarray, iq: np.ndarray) -> None:
        assert len(ii) == len(iq)
        scenarios.append({
            "name": name,
            "in_i": ii.astype(np.int16),
            "in_q": iq.astype(np.int16),
        })

    # 1. Zero input (10 frames)
    z = np.zeros(10 * M, dtype=np.int16)
    add("zero", z, z)

    # 2. Positive & negative impulse (10 frames, exercises all P taps in phase 0 and phase 63)
    imp_i = np.zeros(10 * M, dtype=np.int16)
    imp_q = np.zeros(10 * M, dtype=np.int16)
    imp_i[0] = 32767
    imp_q[M - 1] = -32768
    add("impulse", imp_i, imp_q)

    # 3. Positive channel center tone (bin 7, 10 frames)
    t_pos = make_tone(cfg, bin_to_freq_hz(7, cfg.sample_rate_hz, M), num_frames=10, amplitude=0.8)
    add("tone_pos_bin7", *quantize_iq(t_pos, cfg))

    # 4. Negative channel center tone (bin 53 = -11*fs/64, 10 frames)
    t_neg = make_tone(cfg, bin_to_freq_hz(53, cfg.sample_rate_hz, M), num_frames=10, amplitude=0.8)
    add("tone_neg_bin53", *quantize_iq(t_neg, cfg))

    # 5. Nyquist tone (bin 32, 10 frames)
    t_nyq = make_tone(cfg, bin_to_freq_hz(32, cfg.sample_rate_hz, M), num_frames=10, amplitude=0.85)
    add("tone_nyquist_bin32", *quantize_iq(t_nyq, cfg))

    # 6. Channel boundary tone (between bins 10 and 11, 10 frames)
    t_edge = make_tone(cfg, 10.5 * cfg.channel_spacing_hz, num_frames=10, amplitude=0.75)
    add("tone_boundary_10p5", *quantize_iq(t_edge, cfg))

    # 7. Multi-tone simultaneous (10 frames)
    tones = [(0, 0.14), (5, 0.18), (19, 0.12), (32, 0.10), (45, 0.16), (61, 0.15)]
    mt = np.zeros(10 * M, dtype=np.complex128)
    for b, a in tones:
        mt += make_tone(cfg, bin_to_freq_hz(b, cfg.sample_rate_hz, M), num_frames=10, amplitude=a)
    add("multitone", *quantize_iq(mt, cfg))

    # 8. Near full-scale DC (-32768, +32767) to hit exact output saturation limits
    dc_i = np.full(10 * M, 32767, dtype=np.int16)
    dc_q = np.full(10 * M, -32768, dtype=np.int16)
    add("near_fullscale_dc", dc_i, dc_q)

    # 9. Saturation stress: full-scale square/impulse-like rail patterns
    sat_i = np.where((np.arange(10 * M) % 2) == 0, -32768, 32767).astype(np.int16)
    sat_q = np.where((np.arange(10 * M) % 4) < 2, 32767, -32768).astype(np.int16)
    # Also inject a coherent -32768 DC tone on channel 0 to guarantee clip at output
    sat_i[: 8 * M] = -32768
    sat_q[: 8 * M] = -32768
    add("saturation_stress", sat_i, sat_q)

    # 10. Rounding tie stress: exact odd/even values across all phases
    rnd_vals = np.array([1, -1, 2, -2, 3, -3, 16384, -16384, 8192, -8192, 4096, -4096, 1024, -1024, 513, -513], dtype=np.int16)
    rnd_i = np.resize(rnd_vals, 10 * M)
    rnd_q = np.resize(rnd_vals[::-1], 10 * M)
    add("rounding_stress", rnd_i, rnd_q)

    # 11. Fixed-seed random full-range IQ (12 frames)
    rand_i = rng.integers(-32768, 32768, size=12 * M, dtype=np.int16)
    rand_q = rng.integers(-32768, 32768, size=12 * M, dtype=np.int16)
    add("random_iq_seeded", rand_i, rand_q)

    # 12. Reset-recovery scenario (clean 9-frame tone; TB injects partial frame + reset before it!)
    t_rec = make_tone(cfg, bin_to_freq_hz(23, cfg.sample_rate_hz, M), num_frames=P + 1, amplitude=0.7)
    add("post_reset_bin23", *quantize_iq(t_rec, cfg))

    return scenarios


def write_rtl_vectors(cfg: ChannelizerConfig, out_dir: Path | str) -> Dict[str, object]:
    """Write plain-text integer vectors for the self-checking VHDL-2008 testbench.

    Format of `tb_manifest.txt`:
      <num_scenarios>
      <name> <num_input_samples> <num_output_samples>
    Each scenario writes:
      <name>_in.txt  : lines of `I Q` (signed decimal integers)
      <name>_exp.txt : lines of `I Q ch_idx last` (signed/unsigned decimal integers)
    """
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    scenarios = build_rtl_test_scenarios(cfg)

    manifest_lines: List[str] = [str(len(scenarios))]
    summary = []
    total_sat_out = 0
    total_sat_pfb = 0
    total_sat_fft = 0

    for sc in scenarios:
        name = str(sc["name"])
        in_i = sc["in_i"]
        in_q = sc["in_q"]
        assert isinstance(in_i, np.ndarray) and isinstance(in_q, np.ndarray)

        res = run_fixed_pfb_channelizer(in_i, in_q, cfg)
        num_frames, M = res.out_i.shape
        n_in = int(len(in_i))
        n_out = int(num_frames * M)

        with (target / f"{name}_in.txt").open("w", encoding="ascii", newline="\n") as f:
            for i_val, q_val in zip(in_i.tolist(), in_q.tolist()):
                f.write(f"{int(i_val)} {int(q_val)}\n")

        with (target / f"{name}_exp.txt").open("w", encoding="ascii", newline="\n") as f:
            for m in range(num_frames):
                for k in range(M):
                    last = 1 if k == (M - 1) else 0
                    f.write(f"{int(res.out_i[m, k])} {int(res.out_q[m, k])} {k} {last}\n")

        manifest_lines.append(f"{name} {n_in} {n_out}")
        total_sat_out += res.stats.out_sat_count
        total_sat_pfb += res.stats.pfb_sat_count
        total_sat_fft += res.stats.fft_sat_count
        summary.append({
            "name": name,
            "num_input_samples": n_in,
            "num_output_samples": n_out,
            "pfb_acc_max_abs": res.stats.pfb_acc_max_abs,
            "pfb_sat_count": res.stats.pfb_sat_count,
            "fft_sat_count": res.stats.fft_sat_count,
            "out_sat_count": res.stats.out_sat_count,
        })

    (target / "tb_manifest.txt").write_text("\n".join(manifest_lines) + "\n", encoding="ascii")
    return {
        "num_scenarios": len(scenarios),
        "scenarios": summary,
        "total_sat_pfb": total_sat_pfb,
        "total_sat_fft": total_sat_fft,
        "total_sat_out": total_sat_out,
    }
