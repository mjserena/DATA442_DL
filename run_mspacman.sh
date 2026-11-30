#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$HOME/Documents/GitHub/DATA442_DL"
echo "$PROJECT_DIR"
cd "$PROJECT_DIR"

source .venv/bin/activate

if [[ ! -f MsPacman_DL.py ]]; then
    echo "MsPacman_DL.py not found in $PROJECT_DIR" >&2
    exit 1
fi

START_TIME=$(date '+%Y-%m-%d %H:%M:%S')

python -u MsPacman_DL.py \
    --num_episodes=10 \
    --experiment=baseline \
    >> pacman_output_baseline.log 2>&1 < /dev/null &

pid=$!

echo "Ms. Pac-Man started at $START_TIME"
echo "Process ID (PID): $pid"
echo "Log: $PROJECT_DIR/pacman_output_baseline.log"