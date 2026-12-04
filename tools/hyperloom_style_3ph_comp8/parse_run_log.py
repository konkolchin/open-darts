"""Parse open-DARTS ``run.log`` timing and iteration counters."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


_RE_TOTAL = re.compile(r"Total elapsed\s+([0-9.eE+-]+)\s+sec")
_RE_SIM = re.compile(r"^\tsimulation\s+([0-9.eE+-]+)\s+sec", re.M)
_RE_INIT = re.compile(r"^\tinitialization\s+([0-9.eE+-]+)\s+sec", re.M)
_RE_LS_SETUP = re.compile(r"linear solver setup\s+([0-9.eE+-]+)\s+sec")
_RE_LS_SOLVE = re.compile(r"linear solver solve\s+([0-9.eE+-]+)\s+sec")
_RE_GPU_INTERP = re.compile(r"gpu interpolation\s+([0-9.eE+-]+)\s+sec")
_RE_TS = re.compile(
    r"----- TS\s*=\s*(\d+)\((\d+)\),\s*NI\s*=\s*(\d+)\((\d+)\),\s*LI\s*=\s*(\d+)\((\d+)\)\s*-----"
)
_RE_T_FINAL = re.compile(r"T\s*=\s*([0-9.eE+-]+),\s*DT\s*=")


def parse_run_log(path: str | Path) -> dict[str, Any]:
    text = Path(path).read_text(errors="replace")
    out: dict[str, Any] = {"log_path": str(path), "ok_parse": True}

    def _last(rx: re.Pattern[str]) -> float | None:
        ms = list(rx.finditer(text))
        return float(ms[-1].group(1)) if ms else None

    out["total_elapsed_s"] = _last(_RE_TOTAL)
    out["simulation_s"] = _last(_RE_SIM)
    out["initialization_s"] = _last(_RE_INIT)
    out["linear_solver_setup_s"] = _last(_RE_LS_SETUP)
    out["linear_solver_solve_s"] = _last(_RE_LS_SOLVE)
    gpu_vals = [float(m.group(1)) for m in _RE_GPU_INTERP.finditer(text)]
    out["gpu_interpolation_s"] = sum(gpu_vals) if gpu_vals else None

    ts = list(_RE_TS.finditer(text))
    if ts:
        m = ts[-1]
        out["TS"] = int(m.group(1))
        out["TS_wasted"] = int(m.group(2))
        out["NI"] = int(m.group(3))
        out["NI_wasted"] = int(m.group(4))
        out["LI"] = int(m.group(5))
        out["LI_wasted"] = int(m.group(6))
    else:
        out["ok_parse"] = False

    t_vals = [float(m.group(1)) for m in _RE_T_FINAL.finditer(text)]
    out["final_T"] = t_vals[-1] if t_vals else None
    return out
