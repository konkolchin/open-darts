"""Baseline + short Hyperloom-style search cycle for ``models/3ph_comp8``."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from run_once import run_once
from validate import validate_candidate


def _median_time(runs: list[dict[str, Any]]) -> float | None:
    vals = []
    for r in runs:
        log = r.get("log") or {}
        v = log.get("total_elapsed_s")
        if v is None:
            v = r.get("wall_s")
        if v is not None:
            vals.append(float(v))
    return float(statistics.median(vals)) if vals else None


def _summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n": len(runs),
        "exit_codes": [r.get("exit_code") for r in runs],
        "wall_s": [r.get("wall_s") for r in runs],
        "total_elapsed_s": [(r.get("log") or {}).get("total_elapsed_s") for r in runs],
        "TS": [(r.get("log") or {}).get("TS") for r in runs],
        "NI": [(r.get("log") or {}).get("NI") for r in runs],
        "LI": [(r.get("log") or {}).get("LI") for r in runs],
        "median_total_elapsed_s": _median_time(runs),
    }


DEFAULT_CANDIDATES: list[dict[str, Any]] = [
    {"name": "omp4", "omp_num_threads": 4, "solver_family": "rocalution_cpr", "linear_tol": 1e-3},
    {"name": "omp16", "omp_num_threads": 16, "solver_family": "rocalution_cpr", "linear_tol": 1e-3},
    {"name": "lin_tol_1e-2", "omp_num_threads": 8, "solver_family": "rocalution_cpr", "linear_tol": 1e-2},
    {"name": "lin_tol_1e-4", "omp_num_threads": 8, "solver_family": "rocalution_cpr", "linear_tol": 1e-4},
    {"name": "cudss", "omp_num_threads": 8, "solver_family": "gpu_cudss", "linear_tol": 1e-3},
    {
        "name": "gmres_restart_20",
        "omp_num_threads": 8,
        "solver_family": "rocalution_cpr",
        "linear_tol": 1e-3,
        "gmres_restart": 20,
    },
]


def run_cycle(
    case_dir: Path,
    out_root: Path,
    *,
    platform: str = "gpu",
    baseline_knobs: dict[str, Any] | None = None,
    n_baseline: int = 3,
    n_candidate: int = 2,
    candidates: list[dict[str, Any]] | None = None,
    budget_s: float = 5400.0,
) -> dict[str, Any]:
    out_root.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    baseline_knobs = baseline_knobs or {
        "name": "baseline",
        "omp_num_threads": 8,
        "solver_family": "rocalution_cpr",
        "linear_tol": 1e-3,
        "linear_max_iters": 50,
        "skip_plot": True,
        "hip_visible_devices": "0",
    }
    candidates = candidates or DEFAULT_CANDIDATES

    cycle: dict[str, Any] = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform,
        "baseline_knobs": baseline_knobs,
        "baseline_runs": [],
        "candidates": [],
        "champion": None,
        "budget_s": budget_s,
    }

    print(f"[cycle] baseline x{n_baseline}: {baseline_knobs}", flush=True)
    base_runs: list[dict[str, Any]] = []
    for i in range(n_baseline):
        wd = out_root / "baseline" / f"run_{i}"
        r = run_once(case_dir, wd, baseline_knobs, platform=platform)
        # strip solution list if present
        r.pop("solution", None)
        base_runs.append(r)
        print(
            f"  baseline[{i}] exit={r.get('exit_code')} wall={r.get('wall_s'):.2f} "
            f"elapsed={(r.get('log') or {}).get('total_elapsed_s')}",
            flush=True,
        )
        if time.perf_counter() - t_start > budget_s:
            break
    cycle["baseline_runs"] = [{"metrics_path": str(Path(r["work_dir"]) / "metrics.json"), **{k: r[k] for k in r if k != "traceback"}} for r in base_runs]
    # Reload light metrics from disk for validation (with solution_path)
    base_for_val = []
    for r in base_runs:
        m = json.loads((Path(r["work_dir"]) / "metrics.json").read_text())
        if (Path(r["work_dir"]) / "solution.npy").exists():
            m["solution_path"] = str(Path(r["work_dir"]) / "solution.npy")
        base_for_val.append(m)

    cycle["baseline_summary"] = _summarize(base_for_val)
    champion = {"knobs": baseline_knobs, "summary": cycle["baseline_summary"], "name": "baseline"}
    cycle["champion"] = champion

    for cand in candidates:
        if time.perf_counter() - t_start > budget_s:
            print("[cycle] budget exhausted; stopping proposals", flush=True)
            break
        name = cand.get("name", "cand")
        knobs = {**baseline_knobs, **cand}
        print(f"[cycle] candidate {name}: {knobs}", flush=True)
        cand_runs: list[dict[str, Any]] = []
        for i in range(n_candidate):
            if time.perf_counter() - t_start > budget_s:
                break
            wd = out_root / "candidates" / name / f"run_{i}"
            r = run_once(case_dir, wd, knobs, platform=platform)
            r.pop("solution", None)
            cand_runs.append(r)
            print(
                f"  {name}[{i}] exit={r.get('exit_code')} wall={r.get('wall_s'):.2f} "
                f"elapsed={(r.get('log') or {}).get('total_elapsed_s')}",
                flush=True,
            )
        cand_for_val = []
        for r in cand_runs:
            m = json.loads((Path(r["work_dir"]) / "metrics.json").read_text())
            if (Path(r["work_dir"]) / "solution.npy").exists():
                m["solution_path"] = str(Path(r["work_dir"]) / "solution.npy")
            cand_for_val.append(m)
        decision = validate_candidate(base_for_val, cand_for_val)
        entry = {
            "name": name,
            "knobs": knobs,
            "summary": _summarize(cand_for_val),
            "decision": decision,
        }
        cycle["candidates"].append(entry)
        print(f"  decision keep={decision.get('keep')} reasons={decision.get('reasons')}", flush=True)
        if decision.get("keep"):
            champion = {"knobs": knobs, "summary": entry["summary"], "name": name, "decision": decision}
            cycle["champion"] = champion
            # Update baseline for subsequent fidelity checks to the kept champion's first solution
            base_for_val = cand_for_val

    cycle["elapsed_wall_s"] = time.perf_counter() - t_start
    cycle["finished_utc"] = datetime.now(timezone.utc).isoformat()
    (out_root / "cycle_result.json").write_text(json.dumps(cycle, indent=2, default=str))
    return cycle


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case-dir", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--platform", default="gpu", choices=["gpu", "cpu"])
    p.add_argument("--n-baseline", type=int, default=3)
    p.add_argument("--n-candidate", type=int, default=2)
    p.add_argument("--budget-s", type=float, default=5400.0)
    args = p.parse_args()
    cycle = run_cycle(
        args.case_dir,
        args.out_root,
        platform=args.platform,
        n_baseline=args.n_baseline,
        n_candidate=args.n_candidate,
        budget_s=args.budget_s,
    )
    print(json.dumps({"champion": cycle.get("champion"), "elapsed_wall_s": cycle.get("elapsed_wall_s")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
