# Hyperloom-style optimizer for `models/3ph_comp8`

Small harness that measures AMD-GPU (or CPU) runs of the 8-component compositional case, proposes safe performance knobs, validates solution fidelity, and keeps only verified speedups.

## Quick start (Droplet / GPU host)

```bash
source /path/to/conda/etc/profile.d/conda.sh
conda activate open-darts-session
export ROCM_PATH=/opt/rocm
export PATH="/opt/rocm/bin:$PATH"
export LD_LIBRARY_PATH="/opt/rocm/lib:${LD_LIBRARY_PATH:-}"

cd /path/to/open-darts
python tools/hyperloom_style_3ph_comp8/search_cycle.py \
  --case-dir models/3ph_comp8 \
  --out-root /tmp/3ph_comp8_opt_cycle \
  --platform gpu \
  --n-baseline 3 \
  --n-candidate 2 \
  --budget-s 5400
```

Single run:

```bash
python tools/hyperloom_style_3ph_comp8/run_once.py \
  --case-dir models/3ph_comp8 \
  --work-dir /tmp/3ph_run \
  --platform gpu \
  --knobs-json '{"omp_num_threads":8,"solver_family":"rocalution_cpr","linear_tol":1e-3}'
```

See the Project plan: `docs/open-darts-hyperloom-style-plan.md` in the agent store (or the companion report after a cycle).
