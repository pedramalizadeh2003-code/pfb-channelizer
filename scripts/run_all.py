#!/usr/bin/env python3
"""Single-command end-to-end verification: tables -> pytest (incl. GHDL RTL sim) -> DSP plots."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run_step(title: str, cmd: list[str]) -> int:
    print(f"\n=== {title} ===")
    print("$ " + " ".join(cmd))
    proc = subprocess.run(cmd, cwd=ROOT, check=False)
    print(f"--- {title}: exit code {proc.returncode} ---")
    return proc.returncode


def main() -> int:
    py = sys.executable
    steps = [
        ("1. Generate deterministic coeff/twiddle tables", [py, "scripts/generate_tables.py"]),
        ("2. Run full pytest suite (models + DSP + GHDL bit-exact RTL)", [py, "-m", "pytest", "-v", "tests"]),
        ("3. Compute DSP quality metrics & generate plots", [py, "scripts/analyze_and_plot.py"]),
    ]

    for title, cmd in steps:
        rc = _run_step(title, cmd)
        if rc != 0:
            print(f"\nFAILED at step: {title}")
            return rc

    print("\nALL VERIFICATION STEPS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
