#!/usr/bin/env bash
# env_setup_dws.sh — one-time environment setup on the DWS LOGIN node (has internet).
# Installs a private Miniconda + Python 3.11 env in $WORK, the deps, and validates the
# TabPFN-3 / TabFM APIs on CPU (which also pre-downloads their weights into HF_HOME).
#
# Run:  ssh dws 'nohup bash /work/tpclimateweb/tfm_benchmark/code/env_setup_dws.sh \
#                  > /work/tpclimateweb/tfm_benchmark/setup.log 2>&1 &'
set -uo pipefail

WORK=/work/tpclimateweb
ROOT=$WORK/tfm_benchmark
MC=$WORK/miniconda3
ENV=$ROOT/env
export HF_HOME=$ROOT/hf_cache
mkdir -p "$ROOT/logs" "$ROOT/results" "$HF_HOME"

echo "[setup] $(date) starting"

# 1. Miniconda
if [ ! -x "$MC/bin/conda" ]; then
  echo "[setup] installing Miniconda -> $MC"
  cd "$WORK"
  curl -fsSL -o mc.sh https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
  bash mc.sh -b -p "$MC" && rm -f mc.sh
fi
source "$MC/etc/profile.d/conda.sh"
# Use conda-forge (no Anaconda Terms-of-Service gate that blocks the defaults channel).
conda config --system --set channel_priority flexible 2>/dev/null || true

# 2. Python 3.11 env
if [ ! -x "$ENV/bin/python" ]; then
  echo "[setup] creating python 3.11 env -> $ENV (conda-forge)"
  conda create -y -p "$ENV" -c conda-forge --override-channels python=3.11
fi
conda activate "$ENV"
if ! command -v python >/dev/null; then
  echo "[setup] FATAL: env creation failed — python not on PATH"; exit 1
fi
python --version

# 3. Dependencies
echo "[setup] pip installing (torch cu124 + tabpfn + tabfm + data libs)"
pip install -q --upgrade pip
pip install -q numpy pandas pyarrow scikit-learn huggingface_hub
pip install -q torch --index-url https://download.pytorch.org/whl/cu124
pip install -q tabpfn            || echo "[warn] tabpfn install issue"
pip install -q tabfm            || echo "[warn] 'tabfm' pip name may differ — check PyPI/GitHub"

# 4. Validate model APIs on CPU (also triggers weight download into HF_HOME)
echo "[setup] validating TFM APIs on CPU (tiny synthetic fit/predict)"
python - <<'PY'
import json, numpy as np
X = np.random.rand(64, 50).astype("float32"); y = np.random.rand(64).astype("float32")
Xq = np.random.rand(4, 50).astype("float32")
res = {}
for name, imp in [("tabpfn3", "from tabpfn import TabPFNRegressor as R"),
                  ("tabfm",   "from tabfm import TabFMRegressor as R")]:
    try:
        ns = {}
        exec(imp, ns)
        m = ns["R"](device="cpu")
        m.fit(X, y)
        p = m.predict(Xq)
        res[name] = {"status": "OK", "sample_pred": [float(v) for v in np.ravel(p)[:2]]}
    except Exception as e:
        res[name] = {"status": "ERR", "error": repr(e)}
print("VALIDATION:", json.dumps(res))
PY

echo "[setup] $(date) done. If a model shows ERR above, fix build_model() in tfm_benchmark.py."
