"""Verify deterministic table generation and exact Python <-> VHDL consistency."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from model.coefficients import generate_all_tables, generate_prototype_float
from model.config import load_config

ROOT = Path(__file__).resolve().parent.parent


def _parse_vhdl_int_array(text: str, constant_name: str) -> list[int]:
    pattern = rf"constant\s+{re.escape(constant_name)}\s*:\s*\w+\s*:=\s*\((.*?)\);"
    match = re.search(pattern, text, flags=re.DOTALL)
    assert match is not None, f"Could not find VHDL constant {constant_name}"
    return [int(tok.strip()) for tok in match.group(1).split(",") if tok.strip()]


def test_deterministic_generation_matches_committed_json() -> None:
    cfg = load_config()
    tables_a = generate_all_tables(cfg)
    tables_b = generate_all_tables(cfg)
    assert tables_a == tables_b
    assert tables_a["sha256"] == tables_b["sha256"]

    json_path = ROOT / "config" / "generated_tables.json"
    assert json_path.exists(), "Run scripts/generate_tables.py first"
    committed = json.loads(json_path.read_text(encoding="utf-8"))
    assert committed == tables_a


def test_python_and_vhdl_tables_are_identical() -> None:
    cfg = load_config()
    tables = generate_all_tables(cfg)
    vhdl_path = ROOT / "rtl" / "channelizer_pkg.vhd"
    assert vhdl_path.exists(), "Run scripts/generate_tables.py first"
    vhdl_text = vhdl_path.read_text(encoding="ascii")

    assert f"Table SHA-256: {tables['sha256']}" in vhdl_text

    vhdl_proto = _parse_vhdl_int_array(vhdl_text, "C_PROTO_COEFFS")
    vhdl_wr = _parse_vhdl_int_array(vhdl_text, "C_TWIDDLE_RE")
    vhdl_wi = _parse_vhdl_int_array(vhdl_text, "C_TWIDDLE_IM")

    assert vhdl_proto == tables["prototype_fixed"]
    assert vhdl_wr == tables["twiddle_re_fixed"]
    assert vhdl_wi == tables["twiddle_im_fixed"]
    assert len(vhdl_proto) == cfg.total_taps == 512
    assert len(vhdl_wr) == cfg.num_channels // 2 == 32
    assert len(vhdl_wi) == cfg.num_channels // 2 == 32


def test_prototype_symmetry_and_unity_gain() -> None:
    cfg = load_config()
    h = generate_prototype_float(cfg)
    assert h.size == 512
    assert np.allclose(h, h[::-1], atol=1e-15)
    assert abs(float(np.sum(h)) - 1.0) < 1e-14


def test_twiddle_unit_magnitude_and_range() -> None:
    cfg = load_config()
    tables = generate_all_tables(cfg)
    wr = np.array(tables["twiddle_re_fixed"], dtype=np.float64) / float(1 << cfg.twiddle_frac_bits)
    wi = np.array(tables["twiddle_im_fixed"], dtype=np.float64) / float(1 << cfg.twiddle_frac_bits)
    mags = np.sqrt(wr * wr + wi * wi)
    assert np.allclose(mags, 1.0, atol=2e-4)
    # W_64^0 = +1, W_64^16 = -j
    assert tables["twiddle_re_fixed"][0] == 32767
    assert tables["twiddle_im_fixed"][0] == 0
    assert tables["twiddle_re_fixed"][16] == 0
    assert tables["twiddle_im_fixed"][16] == -32768
