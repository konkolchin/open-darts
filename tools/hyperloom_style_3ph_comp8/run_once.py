"""Run ``models/3ph_comp8`` once with optional knobs; emit JSON metrics."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _apply_env(knobs: dict[str, Any]) -> None:
    omp = knobs.get("omp_num_threads")
    if omp is not None:
        os.environ["OMP_NUM_THREADS"] = str(int(omp))
    if knobs.get("hip_visible_devices") is not None:
        os.environ["HIP_VISIBLE_DEVICES"] = str(knobs["hip_visible_devices"])
    if knobs.get("skip_plot", True):
        os.environ["OD_OPT_SKIP_PLOT"] = "1"


def _build_model(knobs: dict[str, Any]):
    # Import after env so OpenMP / HIP visibility are set.
    from model import Model  # type: ignore
    from darts.linear_solvers import AMGXCPRSolverSpec, CuDSSSolverSpec

    class TunedModel(Model):
        def set_solver(self):
            super().set_solver()
            family = knobs.get("solver_family", "rocalution_cpr")
            lin_tol = float(knobs.get("linear_tol", self.linear_solver.spec.tolerance))
            lin_iters = int(
                knobs.get("linear_max_iters", self.linear_solver.spec.max_iterations)
            )
            gmres_restart = int(knobs.get("gmres_restart", 0))
            if family == "gpu_cudss":
                self.linear_solver.spec = CuDSSSolverSpec(
                    tolerance=lin_tol,
                    max_iterations=lin_iters,
                    print_level=0,
                    gmres_restart=gmres_restart,
                )
            else:
                # Default AMD path still materializes via AMGXCPRSolverSpec fields
                # that sync into rocALUTION CPR.
                self.linear_solver.spec = AMGXCPRSolverSpec(
                    tolerance=lin_tol,
                    max_iterations=lin_iters,
                    print_level=0,
                    gmres_restart=gmres_restart,
                )
            if "newton_tol" in knobs:
                self.nonlinear_solver.spec.tolerance = float(knobs["newton_tol"])
            if "newton_max_iters" in knobs:
                self.nonlinear_solver.spec.max_iterations = int(
                    knobs["newton_max_iters"]
                )
            if "dt_mult" in knobs:
                self.ts_control.dt_mult = float(knobs["dt_mult"])
            if "dt_max" in knobs:
                self.ts_control.dt_max = float(knobs["dt_max"])

    return TunedModel()


def run_once(
    case_dir: Path,
    work_dir: Path,
    knobs: dict[str, Any],
    platform: str = "gpu",
) -> dict[str, Any]:
    from parse_run_log import parse_run_log

    work_dir.mkdir(parents=True, exist_ok=True)
    # Isolate cwd so run.log / output do not clobber parallel runs.
    for name in ("model.py",):
        src = case_dir / name
        dst = work_dir / name
        if not dst.exists():
            shutil.copy2(src, dst)

    _apply_env(knobs)
    sys.path.insert(0, str(work_dir))
    sys.path.insert(0, str(case_dir))

    result: dict[str, Any] = {
        "knobs": knobs,
        "platform": platform,
        "work_dir": str(work_dir),
        "exit_code": 1,
        "wall_s": None,
        "error": None,
        "solution": None,
    }

    os.chdir(work_dir)
    log_path = work_dir / "run.log"
    if log_path.exists():
        log_path.unlink()

    t0 = time.perf_counter()
    try:
        from darts.engines import redirect_darts_output
        import numpy as np

        redirect_darts_output(str(log_path))
        model = _build_model(knobs)
        model.init(platform=platform)
        model.set_output(output_folder=str(work_dir / "output"))
        model.run(100)
        model.print_timers()
        model.print_stat()

        xn = np.array(model.physics.engine.X, copy=True)
        result["solution"] = xn.tolist()
        result["n_vars"] = int(model.physics.n_vars)
        result["n_res_blocks"] = int(model.reservoir.mesh.n_res_blocks)

        if os.environ.get("OD_OPT_SKIP_PLOT", "1") not in ("1", "true", "True"):
            import matplotlib.pyplot as plt

            nc = model.physics.nc + model.physics.thermal
            nb = model.reservoir.mesh.n_res_blocks
            plt.figure(num=1, figsize=(12, 8), dpi=100)
            for i in range(3):
                plt.subplot(330 + (i + 1))
                plt.plot(xn[i : nb * nc : nc])
            plt.savefig(os.path.join(model.output_folder, "out.png"))

        result["exit_code"] = 0
    except Exception as exc:  # noqa: BLE001 — harness must capture failures
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
    finally:
        result["wall_s"] = time.perf_counter() - t0

    if log_path.exists():
        result["log"] = parse_run_log(log_path)
    else:
        result["log"] = {"ok_parse": False}

    # Drop huge solution from printed JSON unless asked; still written to sidecar.
    sol = result.pop("solution", None)
    out_json = work_dir / "metrics.json"
    out_json.write_text(json.dumps(result, indent=2))
    if sol is not None:
        import numpy as np

        np.save(work_dir / "solution.npy", np.asarray(sol, dtype=float))
        result["solution_path"] = str(work_dir / "solution.npy")
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--case-dir",
        type=Path,
        default=_repo_root() / "models" / "3ph_comp8",
    )
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--knobs-json", type=str, default="{}")
    p.add_argument("--platform", default="gpu", choices=["gpu", "cpu"])
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args(argv)

    knobs = json.loads(args.knobs_json)
    result = run_once(args.case_dir, args.work_dir, knobs, platform=args.platform)
    out = args.out_json or (args.work_dir / "metrics.json")
    # Re-read written file without solution blob
    payload = json.loads(Path(args.work_dir / "metrics.json").read_text())
    if "solution_path" in result:
        payload["solution_path"] = result["solution_path"]
    out.write_text(json.dumps(payload, indent=2))
    print(json.dumps({"exit_code": payload["exit_code"], "wall_s": payload["wall_s"], "log": payload.get("log")}, indent=2))
    return int(payload["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
