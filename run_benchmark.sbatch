#!/bin/bash
#SBATCH --job-name=lcb-bench
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/bench-%j.out

# Starts a private Ollama server on a GPU node, pulls the quantizations under test
# (first run only), and runs ollamaTestScript.py against them.
# Submit from the repo folder:  sbatch run_benchmark.sbatch
# Extra arguments are passed to the script, e.g.:  sbatch run_benchmark.sbatch llama3.1:8b-instruct-q8_0
# Separate hard-problem set:  CODEGEN_SET=hard sbatch run_benchmark.sbatch
# The script resumes from its results CSVs. 10 minutes before the time limit the job stops and
# resubmits itself (up to MAX_ATTEMPTS jobs in total), so a long run finishes on its own.

PROJECT_DIR="$HOME/Master's Project"
OLLAMA_DIR=$HOME/Ollama
OLLAMA=$OLLAMA_DIR/bin/ollama
PYTHON=$HOME/.conda/envs/new_python/bin/python
ATTEMPT=${BENCH_ATTEMPT:-1}
MAX_ATTEMPTS=5

MODELS=(
    llama3.1:8b-instruct-fp16
    llama3.1:8b-instruct-q8_0
    llama3.1:8b-instruct-q4_K_M
)

# Random high port so we don't collide with other jobs on the node
PORT=$(( 20000 + RANDOM % 20000 ))
export OLLAMA_MODELS=$HOME/.ollama/models
export OLLAMA_NOPRUNE=1           # jobs share this folder; never delete another job's in-progress download
export LD_LIBRARY_PATH=$OLLAMA_DIR/lib/ollama:$LD_LIBRARY_PATH
export PYTHONUNBUFFERED=1

echo "Job $SLURM_JOB_ID on $(hostname), port $PORT, attempt $ATTEMPT/$MAX_ATTEMPTS"
nvidia-smi --query-gpu=name,memory.total --format=csv

OLLAMA_HOST=127.0.0.1:$PORT $OLLAMA serve > "$PROJECT_DIR/logs/ollama-server-$SLURM_JOB_ID.log" 2>&1 &
SERVER_PID=$!
trap "kill $SERVER_PID 2>/dev/null" EXIT

# Slurm sends USR1 10 minutes before the time limit (--signal above). Stop the benchmark and
# submit a follow-up job that resumes from the CSVs.
# Rows in the result CSVs, to tell whether an attempt made progress
count_rows() {
    find "$PROJECT_DIR/results" -name "codegen_*.csv" -exec cat {} + 2>/dev/null | wc -l
}
START_ROWS=$(count_rows)

resubmit() {
    echo "Time limit near; stopping attempt $ATTEMPT"
    kill $PY_PID 2>/dev/null
    wait $PY_PID 2>/dev/null
    if (( $(count_rows) == START_ROWS )); then
        echo "No new results this attempt (stuck on one item?); not resubmitting. Check the log."
    elif (( ATTEMPT < MAX_ATTEMPTS )); then
        cd "$PROJECT_DIR"
        sbatch --export=ALL,BENCH_ATTEMPT=$((ATTEMPT + 1)) run_benchmark.sbatch "$@"
    else
        echo "Reached $MAX_ATTEMPTS attempts; not resubmitting. Rerun to continue from the CSVs."
    fi
    exit 0
}
trap 'resubmit "$@"' USR1

# Both the ollama CLI and the Python client read OLLAMA_HOST
export OLLAMA_HOST=http://127.0.0.1:$PORT

for i in $(seq 1 60); do
    curl -s "$OLLAMA_HOST/api/version" >/dev/null && break
    sleep 2
done
curl -s "$OLLAMA_HOST/api/version" >/dev/null || { echo "Ollama server failed to start"; exit 1; }

for model in "${MODELS[@]}"; do
    if ! $OLLAMA list | grep -q "^$model "; then
        echo "Pulling $model..."
        $OLLAMA pull "$model" >/dev/null 2>&1 || { echo "Pull of $model failed"; exit 1; }
    fi
done

cd "$PROJECT_DIR"
# Runs Python in the background so bash can handle USR1 while it waits
$PYTHON ollamaTestScript.py "$@" &
PY_PID=$!
wait $PY_PID
