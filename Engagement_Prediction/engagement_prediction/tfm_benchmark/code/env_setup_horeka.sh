#!/usr/bin/env bash
# env_setup_horeka.sh — one-time env setup on a HoreKa LOGIN node (has internet).
# Mirrors env_setup_dws.sh but pins the exact versions from the working DWS env
# (pip freeze 2026-07-19), so results are comparable across clusters.
# Run:  ssh horeka 'nohup bash $WS/code/env_setup_horeka.sh > $WS/setup.log 2>&1 &'
set -uo pipefail

WS=${WS:-/hkfs/work/workspace/scratch/${USER}-climateweb}
export WS
MC=$WS/miniconda3
ENV=$WS/env
export HF_HOME=$WS/hf_cache
mkdir -p "$WS/logs" "$WS/results_h100" "$HF_HOME"

echo "[setup] $(date) starting on $(hostname)"

# 1. Miniconda
if [ ! -x "$MC/bin/conda" ]; then
  echo "[setup] installing Miniconda -> $MC"
  cd "$WS"
  curl -fsSL -o mc.sh https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
  bash mc.sh -b -p "$MC" && rm -f mc.sh
fi
source "$MC/etc/profile.d/conda.sh"
conda config --system --set channel_priority flexible 2>/dev/null || true

# 2. Python 3.11 env (conda-forge, same as DWS)
if [ ! -x "$ENV/bin/python" ]; then
  echo "[setup] creating python 3.11 env -> $ENV"
  conda create -y -p "$ENV" -c conda-forge --override-channels python=3.11
fi
conda activate "$ENV"
python --version

# 3. Dependencies — pinned to the DWS env (working config for Run H/reseed)
echo "[setup] pip installing pinned deps"
pip install -q --upgrade pip
pip install -q numpy==2.4.6 pandas==3.0.3 pyarrow==25.0.0 scikit-learn==1.9.0 huggingface_hub==1.23.0
pip install -q torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
pip install -q tabfm==1.0.0 || echo "[warn] tabfm install issue"

# 4. Validate TabFM API on CPU (weights are rsync'd from DWS, no download needed)
echo "[setup] validating TabFM API on CPU"
python - <<'PY'
import numpy as np
X = np.random.rand(64, 50).astype("float32"); y = np.random.rand(64).astype("float32")
try:
    from tabfm import TabFMRegressor, tabfm_v1_0_0_pytorch as tfm_pt
    import os
    ckpt = os.path.join(os.environ["WS"], "tabfm_weights")
    if os.path.isdir(os.path.join(ckpt, "regression")):
        base = tfm_pt.load(model_type="regression", checkpoint_path=ckpt, device="cpu")
        m = TabFMRegressor(model=base, n_estimators=1, batch_size=256)
        m.fit(X, y); p = m.predict(X[:4])
        print("VALIDATION: tabfm OK, sample:", [float(v) for v in np.ravel(p)[:2]])
    else:
        print("VALIDATION: weights not staged yet — API import OK, rerun after transfer")
except Exception as e:
    print("VALIDATION: ERR", repr(e))
PY
echo "[setup] $(date) done"
