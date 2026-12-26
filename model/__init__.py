"""Digital PFB+FFT Channelizer reference package (Phase 1)."""

from .config import ChannelizerConfig, load_config, bin_to_freq_hz, freq_hz_to_bin
from .coefficients import generate_prototype_float, generate_prototype_fixed, generate_twiddles_fixed, generate_all_tables
from .float_model import run_float_pfb_channelizer, run_direct_form_filter_bank
from .fixed_model import (
    round_shift_right_even,
    sat_signed,
    run_fixed_pfb_channelizer,
    FixedChannelizerResult,
)

__all__ = [
    "ChannelizerConfig",
    "load_config",
    "bin_to_freq_hz",
    "freq_hz_to_bin",
    "generate_prototype_float",
    "generate_prototype_fixed",
    "generate_twiddles_fixed",
    "generate_all_tables",
    "run_float_pfb_channelizer",
    "run_direct_form_filter_bank",
    "round_shift_right_even",
    "sat_signed",
    "run_fixed_pfb_channelizer",
    "FixedChannelizerResult",
]
