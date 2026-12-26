"""Integration test: compile and run VHDL-2008 RTL in GHDL and verify bit-exact output."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from model.config import load_config
from model.vectors import write_rtl_vectors

ROOT = Path(__file__).resolve().parent.parent


def _find_ghdl() -> str | None:
    env_bin = os.environ.get("GHDL")
    if env_bin and Path(env_bin).exists():
        return env_bin
    on_path = shutil.which("ghdl")
    if on_path:
        return on_path
    fallback = Path.home() / "AppData" / "Local" / "Programs" / "ghdl" / "bin" / "ghdl.exe"
    if fallback.exists():
        return str(fallback)
    return None


def test_ghdl_bit_exact_rtl_simulation() -> None:
    ghdl = _find_ghdl()
    if ghdl is None:
        pytest.skip("GHDL simulator not found in PATH, $GHDL, or LocalAppData")

    cfg = load_config()
    build_dir = ROOT / "build" / "ghdl"
    vec_dir = ROOT / "build" / "vectors"
    build_dir.mkdir(parents=True, exist_ok=True)

    vec_meta = write_rtl_vectors(cfg, vec_dir)

    # Ensure clean work library
    for old_cf in build_dir.glob("*.cf"):
        old_cf.unlink()

    rtl_files = [
        ROOT / "rtl" / "channelizer_pkg.vhd",
        ROOT / "rtl" / "dsp_math_pkg.vhd",
        ROOT / "rtl" / "pfb_channelizer_64.vhd",
        ROOT / "tests" / "tb_pfb_channelizer_64.vhd",
    ]

    # Analyze with VHDL-2008
    for src in rtl_files:
        proc = subprocess.run(
            [ghdl, "-a", "--std=08", str(src)],
            cwd=build_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"GHDL analyze failed on {src.name}:\n{proc.stdout}\n{proc.stderr}"

    # Elaborate
    proc_e = subprocess.run(
        [ghdl, "-e", "--std=08", "tb_pfb_channelizer_64"],
        cwd=build_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_e.returncode == 0, f"GHDL elaborate failed:\n{proc_e.stdout}\n{proc_e.stderr}"

    # Run with absolute vector path (POSIX slashes safe in GHDL on Windows)
    vec_arg = str(vec_dir.resolve()).replace("\\", "/")
    proc_r = subprocess.run(
        [ghdl, "-r", "--std=08", "tb_pfb_channelizer_64", f"-gG_VEC_DIR={vec_arg}"],
        cwd=build_dir,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    combined = proc_r.stdout + "\n" + proc_r.stderr
    assert proc_r.returncode == 0, f"GHDL simulation failed:\n{combined}"
    assert "TB_PASS" in proc_r.stdout, f"Did not see TB_PASS in output:\n{combined}"
    assert "MID_FRAME_RESET_DISCARD=OK" in proc_r.stdout
    assert "OUTPUT_RESET_DISCARD=OK" in proc_r.stdout
    assert "FFT_RESET_DISCARD=OK" in proc_r.stdout

    assert "CONTINUOUS_PASS name=zero" in proc_r.stdout
    assert "CONTINUOUS_PASS name=tone_pos_bin7" in proc_r.stdout

    # Parse structured summary lines for report
    ver = subprocess.run([ghdl, "--version"], capture_output=True, text=True, check=False).stdout.splitlines()[0]
    scenarios = []
    timing = {}
    summary = {}

    for line in proc_r.stdout.splitlines():
        if line.startswith("SCENARIO_PASS "):
            m = dict(re.findall(r"(\w+)=([^\s]+)", line))
            scenarios.append({
                "name": m["name"],
                "in_samples": int(m["in"]),
                "out_samples": int(m["out"]),
                "cycles": int(m["cycles"]),
                "warmup_done": m["warmup_done"],
            })
        elif line.startswith("TIMING "):
            timing = {k: int(v) for k, v in re.findall(r"(\w+)=(-?\d+)", line)}
        elif line.startswith("TB_PASS "):
            summary = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}

    assert timing["frame_period_in"] == cfg.num_channels
    assert timing["frame_period_out"] == cfg.num_channels
    assert timing["frame0_out_span"] == cfg.num_channels
    assert summary["errors"] == 0
    assert summary["scenarios"] == vec_meta["num_scenarios"]
    assert summary["stall_hold_checks"] > 200  # long stalls + random stalls verified

    # Save real simulation report JSON
    report = {
        "simulator": ver,
        "summary": summary,
        "timing_cycles": timing,
        "sustained_cycles_per_sample": timing["frame_period_in"] / float(cfg.num_channels),
        "mid_frame_reset_discard": "OK",
        "output_reset_discard": "OK",
        "fft_reset_discard": "OK",
        "continuous_input_and_output": ["zero", "tone_pos_bin7"],
        "scenarios": scenarios,
        "vector_saturation_summary": {
            "total_sat_pfb": vec_meta["total_sat_pfb"],
            "total_sat_fft": vec_meta["total_sat_fft"],
            "total_sat_out": vec_meta["total_sat_out"],
        },
    }
    report_path = ROOT / "reports" / "rtl_sim_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
