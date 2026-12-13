#!/bin/bash
# =============================================================================
# sync_hpc.sh — Sync engagement_prediction to/from BWUniCluster 3.0
#
# SETUP (run once):
#   1. Edit the three variables below (HPC_USER, HPC_WORKSPACE, LOCAL_ROOT)
#   2. chmod +x sync_hpc.sh
#   3. Run: ./sync_hpc.sh setup   → creates SSH ControlMaster config entry
#
# DAILY WORKFLOW:
#   ./sync_hpc.sh open            → open persistent SSH tunnel (enter OTP once)
#   ./sync_hpc.sh push-data       → upload parquet data file
#   ./sync_hpc.sh push-code       → upload Python scripts (or just use git pull)
#   ./sync_hpc.sh pull-outputs    → download results/model/shap after training
#   ./sync_hpc.sh close           → close tunnel when done
#
# BWUniCluster 3.0 docs: https://wiki.bwhpc.de/e/BwUniCluster3.0
# =============================================================================

# ── Cluster configuration ────────────────────────────────────────────────────
HPC_USER="${HPC_USER:-<your_username>}"
HPC_HOST="uc3.scc.kit.edu"
HPC_PROJECT_DIR="\$HOME/engagement_prediction"   # code lives in $HOME (permanent storage)
HPC_DATA_DIR="/pfs/work9/workspace/scratch/${USER}-topic_modeling_data/engagement_prediction"
LOCAL_ROOT="$(cd "$(dirname "$0")" && pwd)"      # this folder on your Mac
# ─────────────────────────────────────────────────────────────────────────────

SSH_SOCKET="/tmp/uc3_ctrl_${HPC_USER}"
SSH_BASE="ssh -S $SSH_SOCKET ${HPC_USER}@${HPC_HOST}"
RSYNC_SSH="ssh -S $SSH_SOCKET"

# Colours
GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
info()    { echo -e "${GREEN}[sync]${NC} $*"; }
warning() { echo -e "${YELLOW}[warn]${NC} $*"; }
error()   { echo -e "${RED}[error]${NC} $*"; exit 1; }

check_socket() {
    if [ ! -S "$SSH_SOCKET" ]; then
        error "No SSH tunnel open. Run:  ./sync_hpc.sh open"
    fi
}

case "$1" in

# ── setup ─────────────────────────────────────────────────────────────────────
setup)
    info "Adding ControlMaster config to ~/.ssh/config …"
    SSH_CONFIG="$HOME/.ssh/config"
    if grep -q "$HPC_HOST" "$SSH_CONFIG" 2>/dev/null; then
        warning "Entry for $HPC_HOST already exists in $SSH_CONFIG — skipping"
    else
        cat >> "$SSH_CONFIG" <<EOF

# BWUniCluster 3.0 — ControlMaster (enter OTP once, reuse for rsync)
Host uc3
    HostName $HPC_HOST
    User $HPC_USER
    ControlMaster auto
    ControlPath $SSH_SOCKET
    ControlPersist 2h
    ServerAliveInterval 60
EOF
        info "SSH config updated. You can now use 'ssh uc3' as shorthand."
    fi

    echo ""
    info "=== One-time HPC setup (run these ON the cluster after first login) ==="
    cat <<'HPC_CMDS'
    # Create the engagement subfolder inside the existing workspace:
    mkdir -p /pfs/work9/workspace/scratch/${USER}-topic_modeling_data/engagement_prediction/data
    mkdir -p /pfs/work9/workspace/scratch/${USER}-topic_modeling_data/engagement_prediction/outputs

    # Clone the code repo into $HOME (permanent, survives workspace expiry):
    git clone https://github.com/climateweb/ClimateWeb.git $HOME/ClimateWeb
HPC_CMDS
    ;;

# ── open ──────────────────────────────────────────────────────────────────────
open)
    if [ -S "$SSH_SOCKET" ]; then
        info "Tunnel already open (socket: $SSH_SOCKET)"
        exit 0
    fi
    info "Opening persistent SSH tunnel to $HPC_HOST …"
    info "You will be prompted for OTP + password ONCE."
    ssh -M -S "$SSH_SOCKET" -o ControlPersist=2h -fN "${HPC_USER}@${HPC_HOST}"
    info "Tunnel open. OTP will not be needed again for 2 hours."
    ;;

# ── close ─────────────────────────────────────────────────────────────────────
close)
    if [ ! -S "$SSH_SOCKET" ]; then
        warning "No tunnel to close."
        exit 0
    fi
    $SSH_BASE -O exit
    info "Tunnel closed."
    ;;

# ── push-code ─────────────────────────────────────────────────────────────────
# Syncs Python scripts only. Alternative: just 'git pull' on the HPC.
push-code)
    check_socket
    info "Pushing code to ${HPC_USER}@${HPC_HOST}:${HPC_PROJECT_DIR}/ …"
    rsync -avz --progress \
        -e "$RSYNC_SSH" \
        --include="*.py" \
        --include="*.sh" \
        --exclude="data/" \
        --exclude="outputs/" \
        --exclude="logs/" \
        --exclude="__pycache__/" \
        --exclude="*.pyc" \
        "${LOCAL_ROOT}/" \
        "${HPC_USER}@${HPC_HOST}:${HPC_PROJECT_DIR}/"
    info "Code pushed."
    ;;

# ── push-data ─────────────────────────────────────────────────────────────────
# Uploads the parquet data file to the HPC workspace (not $HOME — workspace is faster I/O)
push-data)
    check_socket
    [ -z "$HPC_DATA_DIR" ] && error "Set HPC_DATA_DIR in this script first (run ws_find on HPC)"
    info "Pushing data to ${HPC_USER}@${HPC_HOST}:${HPC_DATA_DIR}/ …"
    rsync -avz --progress \
        -e "$RSYNC_SSH" \
        "${LOCAL_ROOT}/data/" \
        "${HPC_USER}@${HPC_HOST}:${HPC_DATA_DIR}/data/"
    info "Data pushed. On the HPC, update DATA_PATH in config.py to:"
    info "  Path('${HPC_DATA_DIR}/data/tweets_proactive_merged.parquet')"
    ;;

# ── pull-outputs ──────────────────────────────────────────────────────────────
# Downloads results back to your Mac after training finishes
pull-outputs)
    check_socket
    [ -z "$HPC_DATA_DIR" ] && error "Set HPC_DATA_DIR in this script first"
    info "Pulling outputs from HPC …"
    rsync -avz --progress \
        -e "$RSYNC_SSH" \
        --exclude="model/"          `# skip large model weights — keep on HPC` \
        "${HPC_USER}@${HPC_HOST}:${HPC_DATA_DIR}/outputs/" \
        "${LOCAL_ROOT}/outputs/"
    info "Outputs pulled to ${LOCAL_ROOT}/outputs/"
    info "Skipped: outputs/model/ (stays on HPC — large files)"
    ;;

# ── pull-model ────────────────────────────────────────────────────────────────
# Download model too (needed to run predict.py locally)
pull-model)
    check_socket
    [ -z "$HPC_DATA_DIR" ] && error "Set HPC_DATA_DIR in this script first"
    warning "Model directory can be large (several GB). Downloading …"
    rsync -avz --progress \
        -e "$RSYNC_SSH" \
        "${HPC_USER}@${HPC_HOST}:${HPC_DATA_DIR}/outputs/" \
        "${LOCAL_ROOT}/outputs/"
    info "Full outputs (including model) pulled."
    ;;

# ── status ────────────────────────────────────────────────────────────────────
status)
    if [ -S "$SSH_SOCKET" ]; then
        info "SSH tunnel: OPEN ($SSH_SOCKET)"
        $SSH_BASE -O check 2>&1
    else
        warning "SSH tunnel: CLOSED"
    fi
    echo ""
    info "HPC_USER      = $HPC_USER"
    info "HPC_HOST      = $HPC_HOST"
    info "HPC_PROJECT   = $HPC_PROJECT_DIR"
    info "HPC_DATA_DIR  = ${HPC_DATA_DIR:-<not set — run setup>}"
    info "LOCAL_ROOT    = $LOCAL_ROOT"
    ;;

# ── help ──────────────────────────────────────────────────────────────────────
*)
    echo ""
    echo "Usage: ./sync_hpc.sh <command>"
    echo ""
    echo "  setup          First-time SSH config + HPC workspace instructions"
    echo "  open           Open persistent tunnel (enter OTP once)"
    echo "  close          Close tunnel"
    echo "  push-code      Sync .py/.sh files to HPC (or use git pull on HPC)"
    echo "  push-data      Upload parquet data to HPC workspace"
    echo "  pull-outputs   Download results/plots/SHAP from HPC"
    echo "  pull-model     Download full outputs including model weights"
    echo "  status         Show tunnel and config status"
    echo ""
    ;;
esac
