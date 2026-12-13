#!/usr/bin/env bash
# fetch_tabfm_weights_horeka.sh — download google/tabfm-1.0.0-pytorch from HF on the
# HoreKa login node (fast link, avoids the ~6 Mbps UMA-VPN relay) and replicate the
# DWS safetensors→pytorch_model.bin conversion. Pinned to the same snapshot as DWS.
# Run:  nohup bash $WS/code/fetch_tabfm_weights_horeka.sh > $WS/fetch_weights.log 2>&1 &
set -uo pipefail

WS=${WS:-/hkfs/work/workspace/scratch/${USER}-climateweb}
export WS
REV=77cb9cc1b4fd3a9c77fbb9552c218200bb4dab83
export HF_HOME=$WS/hf_cache

source "$WS/miniconda3/etc/profile.d/conda.sh"
conda activate "$WS/env"
pip install -q safetensors

rm -rf "$WS/tabfm_weights"   # drop the partial tar-pipe extract
mkdir -p "$WS/tabfm_weights/regression"

python - <<PY
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

p = snapshot_download("google/tabfm-1.0.0-pytorch", revision="$REV",
                      allow_patterns=["regression/*", "config.json"])
print("snapshot:", p, flush=True)
sd = load_file(p + "/regression/model.safetensors")
print("tensors:", len(sd), flush=True)
tmp = "$WS/tabfm_weights/regression/pytorch_model.bin.tmp"
torch.save(sd, tmp)
import os
os.replace(tmp, "$WS/tabfm_weights/regression/pytorch_model.bin")
print("converted OK", flush=True)
PY

# functional validation: load via the packaged loader + tiny CPU fit/predict
python - <<'PY'
import os
import numpy as np
from tabfm import TabFMRegressor, tabfm_v1_0_0_pytorch as tfm_pt
base = tfm_pt.load(model_type="regression",
                   checkpoint_path=os.path.join(os.environ["WS"], "tabfm_weights"),
                   device="cpu")
m = TabFMRegressor(model=base, n_estimators=1, batch_size=256)
X = np.random.rand(64, 50).astype("float32"); y = np.random.rand(64).astype("float32")
m.fit(X, y); p = m.predict(X[:4])
print("VALIDATION OK, sample:", [float(v) for v in np.ravel(p)[:2]])
PY

touch "$WS/tabfm_weights/.complete"
echo "WEIGHTS-READY $(date)"
