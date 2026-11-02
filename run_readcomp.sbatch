#!/bin/bash
#SBATCH --job-name=readcomp
#SBATCH --partition=gpu-day-long
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --output=logs/readcomp-%j.out

# Reading comprehension benchmark on RepLiQA:
#   1. generate: the 8B quantizations answer the questions (readingCompTestScript.py)
#   2. judge:    Llama 3.3 70B fp16 scores the answers with deepeval (readingCompJudge.py)
#   3. facts:    the same judge grades key facts (X of Y) and soundness (readingCompFacts.py)
# The fp16 judge is ~141 GB, so it needs all 4 A100s (40 GB each) on a node.
# Submit from the repo folder:
#   sbatch run_readcomp.sbatch                         # all stages
#   sbatch --gres=gpu:1 run_readcomp.sbatch generate   # answers only (1 GPU is enough)
#   sbatch run_readcomp.sbatch judge                   # re-score existing answers, then grade facts
#   sbatch run_readcomp.sbatch facts                   # fact-level grading only
# All stages resume from their output CSVs. 15 minutes before the time limit the job stops and
# resubmits itself (up to MAX_ATTEMPTS jobs in total), so a long run finishes on its own.
#   sbatch run_readcomp.sbatch faithcheck              # score the hand-graded validation answers
#                                                      # with both faithfulness alternatives

STAGE=${1:-all}
PROJECT_DIR="$HOME/Master's Project"
OLLAMA_DIR=$HOME/Ollama
OLLAMA=$OLLAMA_DIR/bin/ollama
PYTHON=$HOME/.conda/envs/new_python/bin/python
ATTEMPT=${READCOMP_ATTEMPT:-1}
MAX_ATTEMPTS=5

GENERATION_MODELS=(
    llama3.1:8b-instruct-fp16
    llama3.1:8b-instruct-q8_0
    llama3.1:8b-instruct-q4_K_M
)
JUDGE_MODEL=llama3.3:70b-instruct-fp16

# Random high port so we don't collide with other jobs on the node
PORT=$(( 20000 + RANDOM % 20000 ))
export OLLAMA_MODELS=$HOME/.ollama/models
export OLLAMA_NOPRUNE=1           # jobs share this folder; never delete another job's in-progress download
export LD_LIBRARY_PATH=$OLLAMA_DIR/lib/ollama:$LD_LIBRARY_PATH
export PYTHONUNBUFFERED=1
export DEEPEVAL_TELEMETRY_OPT_OUT=YES

echo "Job $SLURM_JOB_ID on $(hostname), port $PORT, stage $STAGE, attempt $ATTEMPT/$MAX_ATTEMPTS"
nvidia-smi --query-gpu=name,memory.total --format=csv

OLLAMA_HOST=127.0.0.1:$PORT $OLLAMA serve > "$PROJECT_DIR/logs/ollama-server-$SLURM_JOB_ID.log" 2>&1 &
SERVER_PID=$!
trap "kill $SERVER_PID 2>/dev/null" EXIT

# Slurm sends USR1 15 minutes before the time limit (--signal above). Stop the current stage and
# submit a follow-up job that resumes from the CSVs, keeping this job's GPU count.
# Rows in the result CSVs, to tell whether an attempt made progress
count_rows() {
    find "$PROJECT_DIR/results" -name "readcomp_*.csv" -exec cat {} + 2>/dev/null | wc -l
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
        sbatch --gres=gpu:${SLURM_GPUS_ON_NODE:-4} --export=ALL,READCOMP_ATTEMPT=$((ATTEMPT + 1)) \
            run_readcomp.sbatch "$STAGE"
    else
        echo "Reached $MAX_ATTEMPTS attempts; not resubmitting. Rerun to continue from the CSVs."
    fi
    exit 0
}
trap resubmit USR1

# Runs Python in the background so bash can handle USR1 while it waits
run_python() {
    $PYTHON "$@" &
    PY_PID=$!
    wait $PY_PID
}

# Both the ollama CLI and the Python clients read OLLAMA_HOST
export OLLAMA_HOST=http://127.0.0.1:$PORT

for i in $(seq 1 60); do
    curl -s "$OLLAMA_HOST/api/version" >/dev/null && break
    sleep 2
done
curl -s "$OLLAMA_HOST/api/version" >/dev/null || { echo "Ollama server failed to start"; exit 1; }

pull_if_missing() {
    if ! $OLLAMA list | grep -q "^$1 "; then
        echo "Pulling $1..."
        $OLLAMA pull "$1" >/dev/null 2>&1 || { echo "Pull of $1 failed"; exit 1; }
    fi
}

cd "$PROJECT_DIR"

if [[ $STAGE == all || $STAGE == generate ]]; then
    for model in "${GENERATION_MODELS[@]}"; do pull_if_missing "$model"; done
    run_python readingCompTestScript.py || exit 1
fi

if [[ $STAGE == all || $STAGE == judge || $STAGE == facts || $STAGE == faithcheck ]]; then
    pull_if_missing "$JUDGE_MODEL"
    # Loading 141 GB from network storage takes ~3 minutes, longer than deepeval waits for a
    # call. Load the judge onto the GPUs first and keep it there for the rest of the job.
    echo "Loading $JUDGE_MODEL..."
    curl -s "$OLLAMA_HOST/api/generate" \
        -d "{\"model\": \"$JUDGE_MODEL\", \"prompt\": \"\", \"keep_alive\": -1, \"options\": {\"num_ctx\": 8192}}" >/dev/null
    export DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE=600
    export DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE=1800
    if [[ $STAGE == faithcheck ]]; then
        $PYTHON judgeFaithfulnessCheck.py || exit 1
    else
        if [[ $STAGE != facts ]]; then
            run_python readingCompJudge.py || exit 1
        fi
        run_python readingCompFacts.py || exit 1
    fi
fi
