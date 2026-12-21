#!/usr/bin/env bash
# One-command Gen 2 NNUE self-play datagen + GPU training + Elo verification runner
# Designed for Vast.ai (EPYC + RTX 4090), Hetzner Dedicated, or AWS EC2 Spot Linux instances.
#
# Usage:
#   bash scripts/cloud_gen2.sh [positions=50000000] [nodes_per_move=5000] [hidden=512] [buckets=8] [epochs=18]
#
# Example (50M positions -> ~25-35 min on 64-96 EPYC cores + RTX 4090):
#   git clone https://github.com/abdullayevziyodulla/ketmon.git && cd ketmon
#   bash scripts/cloud_gen2.sh 50000000 5000 512 8 18
set -euo pipefail

POSITIONS="${1:-50000000}"
NODES="${2:-5000}"
HIDDEN="${3:-512}"
BUCKETS="${4:-8}"
EPOCHS="${5:-18}"
THREADS="$(nproc)"
DATA_FILE="gen2_${POSITIONS}.data"

echo "=== Ketmon Gen 2 NNUE Cloud Pipeline ==="
echo "Threads: ${THREADS} | Target: ${POSITIONS} pos | Nodes/move: ${NODES} | Arch: (768->${HIDDEN})x2->${BUCKETS} | Epochs: ${EPOCHS}"

# 1. Ensure Rust toolchain is installed
if ! command -v cargo >/dev/null 2>&1; then
  echo "[1/5] Installing Rust..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  export PATH="$HOME/.cargo/bin:$PATH"
fi

# 2. Build Gen 1 baseline binary for datagen & Elo comparison
echo "[2/5] Building current Ketmon (Gen 1 NNUE) baseline..."
(cd engine-rs && cargo test --release && cargo build --release)
cp engine-rs/target/release/ketmon ./ketmon-gen1-baseline

# 3. Generate high-quality Gen 2 self-play data across all CPU threads
echo "[3/5] Running multi-threaded self-play datagen (${THREADS} threads)..."
./ketmon-gen1-baseline --datagen \
  --threads "${THREADS}" \
  --positions "${POSITIONS}" \
  --nodes "${NODES}" \
  --hash 16 \
  --out "${DATA_FILE}"

# 4. Train Gen 2 NNUE on GPU (or CPU fallback)
echo "[4/5] Training Gen 2 NNUE..."
PYTHON_BIN="$(command -v python3 || command -v python)"
if ! "${PYTHON_BIN}" -c "import torch, numpy" >/dev/null 2>&1; then
  echo "Installing numpy + PyTorch CUDA..."
  "${PYTHON_BIN}" -m pip install --quiet numpy torch --index-url https://download.pytorch.org/whl/cu126 \
    || "${PYTHON_BIN}" -m pip install --quiet numpy torch
fi

"${PYTHON_BIN}" -u nnue/train_nnue.py \
  --data "${DATA_FILE}" \
  --out engine-rs/nnue/ketmon.nnue \
  --hidden "${HIDDEN}" \
  --buckets "${BUCKETS}" \
  --epochs "${EPOCHS}" \
  --batch-size 16384 \
  --lr 1.2e-3 \
  --wdl-weight 0.35 \
  --eval-scale auto

# 5. Rebuild Ketmon with embedded Gen 2 NNUE, test, and verify Elo vs Gen 1
echo "[5/5] Building Ketmon Gen 2 NNUE and verifying..."
(cd engine-rs && cargo test --release && cargo build --release && ./target/release/ketmon --bench)

if command -v node >/dev/null 2>&1; then
  MATCH_WORKERS=$(( THREADS / 2 ))
  if [ "${MATCH_WORKERS}" -lt 1 ]; then MATCH_WORKERS=1; fi
  if [ "${MATCH_WORKERS}" -gt 16 ]; then MATCH_WORKERS=16; fi
  echo "Running 60-game head-to-head Elo verification (Gen 2 vs Gen 1, ${MATCH_WORKERS} workers)..."
  node scripts/match.mjs ./ketmon-gen1-baseline ./engine-rs/target/release/ketmon 60 2000 50 "${MATCH_WORKERS}"
fi

echo ""
echo "=== DONE! ==="
echo "Copy engine-rs/nnue/ketmon.nnue back to your local repo (only ~800 KB), commit, push, and run:"
echo "  fly deploy --ha=false --remote-only"
