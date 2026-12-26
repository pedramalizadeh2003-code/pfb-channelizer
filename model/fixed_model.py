"""Bit-exact integer fixed-point reference model matching VHDL-2008 RTL."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from .coefficients import generate_prototype_fixed, generate_twiddles_fixed
from .config import ChannelizerConfig


def round_shift_right_even(val: int, shift: int) -> int:
    """Exact convergent rounding (round-half-to-even) followed by arithmetic right shift.

    Identical to VHDL `dsp_math_pkg.round_shift_right_even`.
    Uses Python arbitrary-precision two's-complement floor shift semantics:
      q = val >> shift
      r = val & ((1 << shift) - 1)
      if r > half or (r == half and (q & 1) == 1): return q + 1
      else: return q
    """
    if shift <= 0:
        return int(val)
    v = int(val)
    half = 1 << (shift - 1)
    mask = (1 << shift) - 1
    q = v >> shift
    r = v & mask
    if r > half or (r == half and (q & 1) == 1):
        return q + 1
    return q


def sat_signed(val: int, bits: int) -> Tuple[int, bool]:
    """Two's-complement signed saturation to [-(2^(bits-1)), 2^(bits-1) - 1]."""
    v = int(val)
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    if v > hi:
        return hi, True
    if v < lo:
        return lo, True
    return v, False


def bit_reverse(index: int, num_bits: int) -> int:
    """Bit-reverse `index` using `num_bits` bits."""
    res = 0
    x = int(index)
    for _ in range(num_bits):
        res = (res << 1) | (x & 1)
        x >>= 1
    return res


@dataclass
class FixedChannelizerStats:
    pfb_acc_max_abs: int = 0
    pfb_sat_count: int = 0
    fft_mult_max_abs: int = 0
    fft_sat_count: int = 0
    out_sat_count: int = 0


@dataclass
class FixedChannelizerResult:
    out_i: np.ndarray  # shape (num_frames, M), dtype int16
    out_q: np.ndarray  # shape (num_frames, M), dtype int16
    stats: FixedChannelizerStats

    def as_complex_float(self, out_frac_bits: int = 15) -> np.ndarray:
        scale = float(1 << out_frac_bits)
        return (self.out_i.astype(np.float64) + 1j * self.out_q.astype(np.float64)) / scale


def _radix2_dit_fft_fixed(
    v_re: List[int],
    v_im: List[int],
    wr: List[int],
    wi: List[int],
    cfg: ChannelizerConfig,
    stats: FixedChannelizerStats,
) -> Tuple[List[int], List[int]]:
    """Bit-exact iterative radix-2 DIT FFT with per-stage ÷2 scaling.

    Matches the shared single-butterfly sequential FSM in `pfb_channelizer_64.vhd`.
    """
    M = cfg.num_channels
    stages = cfg.num_fft_stages
    w_int = cfg.fft_internal_width
    tw_frac = cfg.twiddle_frac_bits
    st_shift = cfg.fft_stage_shift

    re = [0] * M
    im = [0] * M
    for i in range(M):
        br = bit_reverse(i, stages)
        re[br] = int(v_re[i])
        im[br] = int(v_im[i])

    for s in range(stages):
        half_len = 1 << s
        span = half_len << 1
        tw_step = M >> (s + 1)  # equals 2^(stages - 1 - s)
        for base in range(0, M, span):
            for j in range(half_len):
                idx_a = base + j
                idx_b = idx_a + half_len
                tw_idx = j * tw_step

                ar, ai = re[idx_a], im[idx_a]
                br_v, bi_v = re[idx_b], im[idx_b]
                w_r, w_i = int(wr[tw_idx]), int(wi[tw_idx])

                # Complex multiply: T = B * W (signed 35-bit intermediate)
                tr_full = br_v * w_r - bi_v * w_i
                ti_full = br_v * w_i + bi_v * w_r
                m_abs = max(abs(tr_full), abs(ti_full))
                if m_abs > stats.fft_mult_max_abs:
                    stats.fft_mult_max_abs = m_abs

                tr = round_shift_right_even(tr_full, tw_frac)
                ti = round_shift_right_even(ti_full, tw_frac)

                # Butterfly add/sub + per-stage right shift by 1 (divide by 2)
                a_r, sat1 = sat_signed(round_shift_right_even(ar + tr, st_shift), w_int)
                a_i, sat2 = sat_signed(round_shift_right_even(ai + ti, st_shift), w_int)
                b_r, sat3 = sat_signed(round_shift_right_even(ar - tr, st_shift), w_int)
                b_i, sat4 = sat_signed(round_shift_right_even(ai - ti, st_shift), w_int)
                stats.fft_sat_count += int(sat1) + int(sat2) + int(sat3) + int(sat4)

                re[idx_a], im[idx_a] = a_r, a_i
                re[idx_b], im[idx_b] = b_r, b_i

    return re, im


def run_fixed_pfb_channelizer(
    in_i: np.ndarray,
    in_q: np.ndarray,
    cfg: ChannelizerConfig,
    h_fixed: np.ndarray | None = None,
    wr_fixed: np.ndarray | None = None,
    wi_fixed: np.ndarray | None = None,
) -> FixedChannelizerResult:
    """Run bit-exact integer PFB+FFT channelizer.

    Inputs `in_i`, `in_q` must be signed `input_width`-bit integers (range [-32768, 32767]).
    Incomplete trailing frame (< M samples) is discarded (matches reset/flush policy).
    """
    M = cfg.num_channels
    P = cfg.taps_per_phase
    in_lo = -(1 << (cfg.input_width - 1))
    in_hi = (1 << (cfg.input_width - 1)) - 1

    xi = [int(v) for v in np.asarray(in_i).ravel().tolist()]
    xq = [int(v) for v in np.asarray(in_q).ravel().tolist()]
    if len(xi) != len(xq):
        raise ValueError("in_i and in_q must have equal length")
    for v in xi + xq:
        if v < in_lo or v > in_hi:
            raise ValueError(f"Input sample {v} outside signed {cfg.input_width}-bit range [{in_lo}, {in_hi}]")

    if h_fixed is None:
        h_fixed = generate_prototype_fixed(cfg)
    if wr_fixed is None or wi_fixed is None:
        wr_fixed, wi_fixed = generate_twiddles_fixed(cfg)

    h_list = [int(v) for v in np.asarray(h_fixed).ravel().tolist()]
    wr_list = [int(v) for v in np.asarray(wr_fixed).ravel().tolist()]
    wi_list = [int(v) for v in np.asarray(wi_fixed).ravel().tolist()]

    num_frames = len(xi) // M
    stats = FixedChannelizerStats()
    out_i = np.zeros((num_frames, M), dtype=np.int16)
    out_q = np.zeros((num_frames, M), dtype=np.int16)

    if num_frames == 0:
        return FixedChannelizerResult(out_i=out_i, out_q=out_q, stats=stats)

    # Delay line history[q][p] = x[(m - p)*M + q], zero-initialized after reset
    hist_i = [[0] * P for _ in range(M)]
    hist_q = [[0] * P for _ in range(M)]

    c_frac = cfg.coeff_frac_bits
    pfb_w = cfg.pfb_out_width
    out_w = cfg.output_width

    for m in range(num_frames):
        v_re = [0] * M
        v_im = [0] * M
        base = m * M
        for q in range(M):
            # Shift delay line for phase q
            for p in range(P - 1, 0, -1):
                hist_i[q][p] = hist_i[q][p - 1]
                hist_q[q][p] = hist_q[q][p - 1]
            hist_i[q][0] = xi[base + q]
            hist_q[q][0] = xq[base + q]

            # Polyphase FIR MAC (signed 36-bit accumulator capacity)
            acc_i = 0
            acc_q = 0
            for p in range(P):
                tap_idx = p * M + (M - 1 - q)
                c = h_list[tap_idx]
                acc_i += hist_i[q][p] * c
                acc_q += hist_q[q][p] * c

            a_abs = max(abs(acc_i), abs(acc_q))
            if a_abs > stats.pfb_acc_max_abs:
                stats.pfb_acc_max_abs = a_abs

            vi_s, sat_i = sat_signed(round_shift_right_even(acc_i, c_frac), pfb_w)
            vq_s, sat_q = sat_signed(round_shift_right_even(acc_q, c_frac), pfb_w)
            stats.pfb_sat_count += int(sat_i) + int(sat_q)
            v_re[q] = vi_s
            v_im[q] = vq_s

        fft_re, fft_im = _radix2_dit_fft_fixed(v_re, v_im, wr_list, wi_list, cfg, stats)

        for k in range(M):
            oi, s1 = sat_signed(fft_re[k], out_w)
            oq, s2 = sat_signed(fft_im[k], out_w)
            stats.out_sat_count += int(s1) + int(s2)
            out_i[m, k] = oi
            out_q[m, k] = oq

    return FixedChannelizerResult(out_i=out_i, out_q=out_q, stats=stats)
