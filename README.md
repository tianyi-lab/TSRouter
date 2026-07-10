# TSRouter: Dynamic Modality-Model Selection for Time Series Reasoning

Official implementation of **[TSRouter: Dynamic Modality-Model Selection for Time Series Reasoning](https://github.com/tianyi-lab/TSRouter)** (COLM 2026).

TSRouter is a graph-based dynamic routing framework that jointly selects the best **modality** (text / visual / mix) and **model** (LLM or VLM) for each time series reasoning query.

LLMs and VLMs have complementary strengths on time series data: LLMs read time series as text sequences and preserve exact numerical detail, while VLMs capture global patterns by visualizing time series but may lose fine-grained information. Models also differ widely in task-specific expertise and inference cost. TSRouter constructs a heterogeneous graph over **task, query, modality, and model** nodes to contextualize the interactions among query characteristics, modality attributes, and model capabilities, and formulates routing as a candidate-scoring problem: each modality-model pair is evaluated based on user-defined performance-cost preferences to select the optimal candidate.

Across four distinct time series reasoning tasks, TSRouter substantially outperforms diverse routing baselines (16%–46% relative improvement), generalizes zero-shot to unseen models and novel tasks, and preserves high performance while reducing computational overhead through cost-aware optimization.

<img src="main_arch.png" width="100%" />

## Repository Structure

```
├── run_exp.py                     # Entry point: data construction + GNN training + evaluation
├── download_data.py               # Download the TSRBench dataset from Hugging Face
├── model/
│   ├── ts_router.py               # TSRouter: 4-partite heterogeneous graph router
│   └── graph_nn.py                # GNN components: HGTConv encoder-decoder, data formulation
├── data_processing/
│   ├── sample_datasets.py         # Sample queries from the time series benchmarks
│   ├── construct_router_data.py   # Build router training data from oracle evaluations
│   ├── compute_ts_features.py     # Time series statistical features + task node features
│   ├── llm_engine.py              # Candidate evaluation via OpenAI-compatible APIs
│   └── utils.py                   # Embedding utilities
├── inference/                     # Candidate model inference on TSRBench
│   ├── text_gpt/                  # Text modality, API models
│   ├── vision_gpt/                # Visual modality, API models
│   ├── multimodal_gpt/            # Mix (text+visual) modality, API models
│   ├── text_opensource/           # Text modality, local models via vLLM
│   └── vision_opensource/         # Visual modality, local models via vLLM
├── evaluation/
│   └── evaluate.py                # Score inference outputs (per-task + overall accuracy)
├── configs/
│   ├── config.yaml                # Hyperparameters, paths, API settings
│   └── model_descriptions.json    # Candidate model descriptions and pricing
└── data/
    ├── oracle_full.csv            # Oracle correctness scores from real API evaluation
    └── token_counts.json          # Per-query token counts for cost computation
```

## Installation

```bash
conda create -n tsrouter python=3.10 -y
conda activate tsrouter
pip install -r requirements.txt
```

## Download the Dataset

TSRouter is trained and evaluated on [TSRBench](https://huggingface.co/datasets/umd-zhou-lab/TSRBench) (4,125 time series reasoning problems across perception, reasoning, prediction, and decision-making). Download it from Hugging Face:

```bash
python download_data.py
```

This places the benchmark under `datasets/TSRBench/`:

```
datasets/TSRBench/
├── perception/perception.jsonl
├── reasoning/{abductive,causal,deductive,etiological,inductive,numerical,temporal_relation}_reasoning.jsonl
├── prediction/{event_prediction,time_series_forecasting}.jsonl
└── decision/{qualitative,quantitative}_decision.jsonl
```

## Candidate Model Inference

TSRouter routes each query to one of six candidate models — LLMs (`qwen3-8b`, `qwen3-32b`, `llama-3.3-70b-instruct-turbo`) for the text modality and VLMs (`qwen3-vl-8b-instruct`, `qwen3-vl-32b-instruct`, `glm-4.5v`) for the visual and mix modalities. The `inference/` scripts run these candidates on TSRBench to produce the oracle correctness scores the router is trained on.

> **Note:** `data/oracle_full.csv` already contains the oracle scores of all candidates, so this step is **optional** — you only need it to reproduce the oracle from scratch or to add new candidate models. Edit the `MODELS` array in each `.sh` file to change which models are run.

### API models (OpenAI-compatible endpoints)

```bash
# Text modality with LLMs
bash inference/text_gpt/text_inference.sh "your_api_base_url" "your_api_key"

# Visual modality with VLMs (time series rendered as line charts)
bash inference/vision_gpt/vision_inference.sh "your_api_base_url" "your_api_key"

# Mix modality with VLMs (text + chart interleaved)
bash inference/multimodal_gpt/evaluate_multimodal_gpt.sh "your_api_base_url" "your_api_key"
```

### Open-source models (local, via vLLM)

```bash
pip install vllm
```

The scripts start a vLLM server for each model in `MODELS`, run all 12 TSRBench task files, then shut the server down (adjust `GPUS`, `VLLM_PORT`, and `--tensor-parallel-size` inside the script for your hardware):

```bash
# Text modality with open-source LLMs
bash inference/text_opensource/text_inference_opensource.sh

# Visual modality with open-source VLMs
bash inference/vision_opensource/vision_inference_opensource.sh
```

### Scoring the outputs

Inference outputs are written to `evaluation/results/<modality>/<dataset>_<model>/generated_answer.json`. Score a model across all tasks with:

```bash
python evaluation/evaluate.py --model qwen3-8b --modality text --workdir ./evaluation
```

This prints per-task and overall accuracy. The resulting correctness indicators per query correspond to the rows of `data/oracle_full.csv` (`task_type, file, line_idx, candidate, modality, score`).

## Train and Evaluate TSRouter

Run the full pipeline (data construction → GNN training → evaluation):

```bash
python run_exp.py
```

Useful options:

```bash
python run_exp.py --skip_data                  # Reuse existing data/router_data.csv
python run_exp.py --scenario "Balance"         # "Performance First" | "Balance" | "Cost First"
python run_exp.py --alpha 0.7                  # Custom performance-cost trade-off (beta = 1 - alpha)
```

Notes:

- `data/oracle_full.csv` ships with this repo and contains the oracle correctness scores of all candidate modality-model pairs collected via real API evaluation, so you do **not** need to re-query the candidate models to train the router.
- To re-collect oracle scores yourself (e.g., for new candidate models), run the scripts in [Candidate Model Inference](#candidate-model-inference) and score the outputs with `evaluation/evaluate.py`.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{yu2026tsrouter,
  title={TSRouter: Dynamic Modality-Model Selection for Time Series Reasoning},
  author={Yu, Fangxu and Feng, Tao and Min, Dehai and Cheng, Lu and Liu, Ge and Zhou, Tianyi},
  booktitle={Conference on Language Modeling (COLM)},
  year={2026}
}
```
