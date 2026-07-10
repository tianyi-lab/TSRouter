MODELS=(
qwen3-8b
qwen3-32b
llama-3.3-70b-instruct-turbo
)

DATASETS=(
  datasets/TSRBench/perception/perception.jsonl
  datasets/TSRBench/reasoning/temporal_relation_reasoning.jsonl
  datasets/TSRBench/reasoning/inductive_reasoning.jsonl
  datasets/TSRBench/reasoning/numerical_reasoning.jsonl
  datasets/TSRBench/reasoning/causal_reasoning.jsonl
  datasets/TSRBench/reasoning/etiological_reasoning.jsonl
  datasets/TSRBench/reasoning/abductive_reasoning.jsonl
  datasets/TSRBench/reasoning/deductive_reasoning.jsonl
  datasets/TSRBench/prediction/time_series_forecasting.jsonl
  datasets/TSRBench/prediction/event_prediction.jsonl
  datasets/TSRBench/decision/qualitative_decision.jsonl
  datasets/TSRBench/decision/quantitative_decision.jsonl
)
WORKDIR="./evaluation"

# OPENAI
OPENAI_BASE_URL=$1
OPENAI_API_KEY=$2

## vLLM and automatic GPU-checking removed. This script will not start or stop any API servers.
## Ensure any required external services (model APIs) are started separately before running this script.

# Main loop: iterate over models
for MODEL in "${MODELS[@]}"; do
  echo ""
  echo "######################################"
  echo "# Processing MODEL: $MODEL"
  echo "######################################"
  echo ""
  
  # (vLLM startup removed) Proceeding with evaluation for model: $MODEL
  
  # Run all datasets for this model
  for DATASET in "${DATASETS[@]}"; do
    echo ""
    echo "=========================================="
    echo "Running MODEL=$MODEL on DATASET=$DATASET"
    echo "=========================================="
    
    # Determine which evaluation script to use based on dataset path
    if [[ "$DATASET" == *"abductive_reasoning"* ]]; then
      # Use vision-specific abductive reasoning evaluation
      SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
      EVAL_SCRIPT="${SCRIPT_DIR}/text_inference_abductive.py"
      
      echo "Using VISION evaluation script: $EVAL_SCRIPT"
      
      # Run vision evaluation with unified parameters (same as simple version)
      python "$EVAL_SCRIPT" \
        --dataset "$DATASET" \
        --model "$MODEL" \
        --workdir "$WORKDIR" \
        --num-workers 8 \
        --openai-api-key "$OPENAI_API_KEY" \
        --openai-base-url "$OPENAI_BASE_URL"
    else
      # Use general vision evaluation script for other datasets
      SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
      EVAL_SCRIPT="${SCRIPT_DIR}/text_inference.py"
      
      echo "Using evaluation script: $EVAL_SCRIPT"
      
      # Run evaluation
      python "$EVAL_SCRIPT" \
        --model "$MODEL" \
        --workdir "$WORKDIR" \
        --dataset "$DATASET" \
        --openai-api-key "$OPENAI_API_KEY" \
        --openai-base-url "$OPENAI_BASE_URL" \
        --num-workers 8
    fi
    
    if [ $? -eq 0 ]; then
      echo "✓ Evaluation completed successfully"
    else
      echo "✗ Evaluation failed with exit code $?"
    fi
  done
  
  # (vLLM stop removed) Completed evaluations for model: $MODEL
  
  echo ""
  echo "######################################"
  echo "# Completed MODEL: $MODEL"
  echo "######################################"
  echo ""
done

echo ""
echo "========================================"
echo "All models and datasets processed!"
echo "========================================"
