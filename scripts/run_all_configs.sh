#!/bin/bash
# Run all Classic4 experiment configurations in parallel.
# Each DiMergeCo configuration gets two threads.

set -euo pipefail
cd "$(dirname "$0")/.."

BIN="${CARGO_TARGET_DIR:-target}/release/examples/run_single_baseline"
DATASET="paper"  # 6460x4667
SEEDS=${1:-3}    # default 3 seeds (pass 10 for full)
if ! [[ "$SEEDS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: SEEDS must be a positive integer, got '$SEEDS'" >&2
    exit 1
fi
if [[ ! -f data/classic4_paper.npy || ! -f data/classic4_paper_labels.npy ]]; then
    echo "Missing Classic4 paper data or labels in data/" >&2
    exit 1
fi
cargo build --locked --release --example run_single_baseline
THREADS=2        # threads per config (lower to allow more parallelism)
CORES=$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN || echo 1)
mkdir -p data/experiment_results
RESULTS_DIR=$(mktemp -d data/experiment_results/run.XXXXXX)
export BIN DATASET SEEDS RESULTS_DIR

export OPENBLAS_NUM_THREADS=1

echo "============================================================"
echo "Classic4 Full Experiment Suite"
echo "Dataset: $DATASET, Seeds: $SEEDS, Threads/config: $THREADS"
echo "Available cores: $CORES"
echo "Results: $RESULTS_DIR"
echo "============================================================"

# Queue the label, block counts, iteration count and thread count.
CMDS_FILE="$RESULTS_DIR/configs"

# Baseline (use 8 threads since SVD benefits from more)
echo "baseline 0 0 0 8" > "$CMDS_FILE"

# DiMergeCo configs: block grids × T_p values
# Focus on promising block grids (learned from small-dataset sweep):
# - Aspect ratio near M/N ≈ 6460/4667 ≈ 1.38
# - Not too many blocks (min block dim must be >> 50)
BLOCKS="2,2 2,3 3,2 3,3 2,4 3,4 4,3 4,4 5,4 4,5 5,5 6,5 8,6 10,7"

# T_p values
TPS="5 10 20 30"

for BLOCK in $BLOCKS; do
    M=${BLOCK%,*}
    N=${BLOCK#*,}
    for TP in $TPS; do
        LABEL="${M}x${N}_tp${TP}"
        echo "$LABEL $M $N $TP $THREADS" >> "$CMDS_FILE"
    done
done

TOTAL=$(wc -l < "$CMDS_FILE")
# Max parallel: use (cores / threads_per_config), cap at total
MAX_PARALLEL=$(( CORES / THREADS ))
if [ "$MAX_PARALLEL" -lt 1 ]; then
    MAX_PARALLEL=1
fi
if [ "$MAX_PARALLEL" -gt "$TOTAL" ]; then
    MAX_PARALLEL=$TOTAL
fi

echo "Total configs: $TOTAL"
echo "Max parallel: $MAX_PARALLEL"
echo "Starting at: $(date)"
echo ""

# Pass arguments directly and keep diagnostics out of the numeric rows.
xargs -n 5 -P "$MAX_PARALLEL" bash -c '
    label=$1
    shift
    "$BIN" "$DATASET" "$@" "$SEEDS" > "$RESULTS_DIR/$label.txt" 2> "$RESULTS_DIR/$label.log"
' _ < "$CMDS_FILE"

echo ""
echo "============================================================"
echo "All experiments complete at: $(date)"
echo "============================================================"

# Aggregate results
echo ""
echo "Aggregating results..."
echo ""

printf "%-16s %4s %4s %4s %8s %8s %8s %8s %8s %8s\n" \
    "Config" "M" "N" "T_p" "NMI" "±" "ARI" "±" "Time" "±"
echo "------------------------------------------------------------------------------------"

sort -k5,5nr "$RESULTS_DIR"/*.txt | awk '{
    if (NF != 10) exit 1
    printf "%-16s %4d %4d %4d %8.4f %8.4f %8.4f %8.4f %8.3f %8.3f\n", \
           $1, $2, $3, $4, $5, $6, $7, $8, $9, $10
}'

echo ""
echo "Paper reported:"
echo "  SCC baseline:     NMI=0.922±0.003  ARI=0.771±0.005"
echo "  DiMergeCo-SCC:    NMI=0.865±0.007  ARI=0.776±0.006  Time=112.5s"
