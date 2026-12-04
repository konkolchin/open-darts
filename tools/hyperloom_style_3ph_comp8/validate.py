"""Correctness-first validation of a candidate vs baseline."""

from __future__ import annotations

from typing import Any

import numpy as np


def _median_metric(runs: list[dict[str, Any]], key: str) -> float | None:
    vals = []
    for r in runs:
        log = r.get("log") or {}
        if key == "wall_s":
            v = r.get("wall_s")
        else:
            v = log.get(key)
        if v is not None:
            vals.append(float(v))
    if not vals:
        return None
    return float(np.median(vals))


def load_solution(path: str) -> np.ndarray:
    return np.load(path)


def compare_solutions(
    baseline: np.ndarray,
    candidate: np.ndarray,
    n_res_blocks: int,
    n_vars: int,
    *,
    diff_norm_tol: float = 1e-2,
    diff_abs_max_tol: float = 1e-1,
) -> dict[str, Any]:
    if baseline.shape != candidate.shape:
        return {
            "pass": False,
            "reason": f"shape mismatch {baseline.shape} vs {candidate.shape}",
        }
    # Compare reservoir blocks only (leading n_res_blocks * n_vars).
    n = n_res_blocks * n_vars
    if baseline.size < n:
        return {"pass": False, "reason": "solution shorter than reservoir block span"}
    b = baseline[:n]
    c = candidate[:n]
    delta = c - b
    # Per-variable range over reservoir blocks.
    b_mat = b.reshape(n_res_blocks, n_vars)
    ranges = np.ptp(b_mat, axis=0)
    ranges = np.where(ranges < 1e-12, 1.0, ranges)
    delta_mat = delta.reshape(n_res_blocks, n_vars)
    norm = float(np.linalg.norm(delta_mat / ranges) / max(n_res_blocks, 1))
    abs_max = float(np.max(np.abs(delta_mat / ranges)))
    ok = norm <= diff_norm_tol and abs_max <= diff_abs_max_tol
    return {
        "pass": ok,
        "norm_l2_normalized": norm,
        "abs_max_normalized": abs_max,
        "diff_norm_tol": diff_norm_tol,
        "diff_abs_max_tol": diff_abs_max_tol,
    }


def validate_candidate(
    baseline_runs: list[dict[str, Any]],
    candidate_runs: list[dict[str, Any]],
    *,
    speedup_keep_frac: float = 0.05,
    iter_blowup: float = 2.0,
) -> dict[str, Any]:
    report: dict[str, Any] = {"keep": False, "reasons": []}

    if not candidate_runs:
        report["reasons"].append("no candidate runs")
        return report
    if any(r.get("exit_code", 1) != 0 for r in candidate_runs):
        report["reasons"].append("non-zero exit")
        return report
    for r in candidate_runs:
        log = r.get("log") or {}
        if not log.get("ok_parse"):
            report["reasons"].append("failed to parse run.log")
            return report
        final_t = log.get("final_T")
        if final_t is None or abs(float(final_t) - 100.0) > 1e-2:
            report["reasons"].append(f"final_T={final_t} not ~100")
            return report

    # Solution fidelity vs first baseline run that has a solution.
    base_sol = None
    base_meta = None
    for r in baseline_runs:
        if r.get("solution_path"):
            base_sol = load_solution(r["solution_path"])
            base_meta = r
            break
    cand_sol = None
    cand_meta = None
    for r in candidate_runs:
        if r.get("solution_path"):
            cand_sol = load_solution(r["solution_path"])
            cand_meta = r
            break
    if base_sol is None or cand_sol is None:
        report["reasons"].append("missing solution.npy for fidelity check")
        return report

    sol = compare_solutions(
        base_sol,
        cand_sol,
        n_res_blocks=int(cand_meta.get("n_res_blocks") or base_meta["n_res_blocks"]),
        n_vars=int(cand_meta.get("n_vars") or base_meta["n_vars"]),
    )
    report["solution"] = sol
    if not sol["pass"]:
        report["reasons"].append("solution fidelity failed")
        return report

    base_time = _median_metric(baseline_runs, "total_elapsed_s") or _median_metric(
        baseline_runs, "wall_s"
    )
    cand_time = _median_metric(candidate_runs, "total_elapsed_s") or _median_metric(
        candidate_runs, "wall_s"
    )
    report["baseline_time_s"] = base_time
    report["candidate_time_s"] = cand_time
    if base_time is None or cand_time is None or base_time <= 0:
        report["reasons"].append("missing timing metrics")
        return report

    speedup = (base_time - cand_time) / base_time
    report["speedup_frac"] = speedup

    base_li = _median_metric(baseline_runs, "LI")
    cand_li = _median_metric(candidate_runs, "LI")
    base_ni = _median_metric(baseline_runs, "NI")
    cand_ni = _median_metric(candidate_runs, "NI")
    report["baseline_LI"] = base_li
    report["candidate_LI"] = cand_li
    report["baseline_NI"] = base_ni
    report["candidate_NI"] = cand_ni

    if base_li and cand_li and cand_li > iter_blowup * base_li:
        report["reasons"].append("LI blow-up")
        return report
    if base_ni and cand_ni and cand_ni > iter_blowup * base_ni:
        report["reasons"].append("NI blow-up")
        return report

    if speedup < speedup_keep_frac:
        report["reasons"].append(
            f"speedup {speedup:.3%} < keep threshold {speedup_keep_frac:.3%}"
        )
        return report

    report["keep"] = True
    report["reasons"].append("correctness + speedup gates passed")
    return report
