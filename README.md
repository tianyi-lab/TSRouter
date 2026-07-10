<h1 align="center">
  TSRouter: Dynamic Modality-Model Selection for Time Series Reasoning
</h1>

<p align="center">
  📄 <a href="https://github.com/tianyi-lab/TSRouter"><strong>Paper</strong></a> |
  🤗 <a href="https://huggingface.co/datasets/umd-zhou-lab/TSRBench"><strong>Dataset</strong></a> |
  🛠️ <a href="https://github.com/tianyi-lab/TSRBench"><strong>TSRBench</strong></a>
</p>

<p align="center">
  <a href="https://yu-fangxu.github.io/">Fangxu Yu</a><sup>1</sup>,
  <a href="https://ft2023.github.io/taofeng.github.io/">Tao Feng</a><sup>2</sup>,
  <a href="https://zhishanq.github.io/">Dehai Min</a><sup>3</sup>,
  <a href="https://lcheng.org/">Lu Cheng</a><sup>3</sup>,
  <a href="https://siebelschool.illinois.edu/about/people/all-faculty/geliu">Ge Liu</a><sup>2</sup>,
  <a href="https://tianyizhou.github.io/">Tianyi Zhou</a><sup>4</sup>
</p>

<p align="center">
  <sup>1</sup>University of Maryland, College Park &nbsp;
  <sup>2</sup>University of Illinois Urbana-Champaign &nbsp;
  <sup>3</sup>University of Illinois Chicago &nbsp;
  <sup>4</sup>Mohamed Bin Zayed University of Artificial Intelligence
</p>

<img src="main_arch.png" width="100%" />

## 🔥 Overview

**TSRouter** is a graph-based dynamic routing framework that jointly selects the best **modality** (text / visual / mix) and **model** (LLM or VLM) for each time series reasoning query.

LLMs and VLMs have complementary strengths on time series data: LLMs read time series as text sequences and preserve exact numerical detail, while VLMs capture global patterns by visualizing time series but may lose fine-grained information. Models also differ widely in task-specific expertise and inference cost. TSRouter constructs a heterogeneous graph over **task, query, modality, and model** nodes to contextualize the interactions among query characteristics, modality attributes, and model capabilities, and formulates routing as a candidate-scoring problem: each modality-model pair is evaluated based on user-defined performance-cost preferences to select the optimal candidate.

## 🚀 Key Features

- 🧭 **Joint modality-model routing**: routes each query to the optimal modality-model pair among text LLMs and visual/mix VLMs, rather than selecting a model alone.
- 💰 **Cost-aware optimization**: a single `alpha` knob trades off performance against inference cost ("Performance First" / "Balance" / "Cost First"), preserving accuracy while reducing computational overhead.
- 🔌 **Zero-shot plug-and-play generalization**: routes to unseen models and novel tasks without retraining, and substantially outperforms diverse routing baselines with 16%–46% relative improvements on four time series reasoning task categories.

## 🖥️ Installation

```bash
conda create -n tsrouter python=3.10 -y
conda activate tsrouter
pip install -r requirements.txt
```

## 📥 Download the Dataset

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

## 🤖 Candidate Model Inference

TSRouter routes each query to one of six open-source candidate models — LLMs (`Qwen3-8B`, `Qwen3-32B`, `Llama-3.3-70B-Instruct`) for the text modality and VLMs (`Qwen3-VL-8B-Instruct`, `Qwen3-VL-32B-Instruct`, `GLM-4.5V`) for the visual and mix modalities. The `inference/` scripts run these candidates on TSRBench with [vLLM](https://github.com/vllm-project/vllm) to produce the oracle correctness scores the router is trained on. This step is **required** before training (edit the `MODELS` array in each `.sh` file to change which models are run).

```bash
pip install vllm
```

Each script starts a local vLLM server for every model in its `MODELS` list, runs all 12 TSRBench task files, then shuts the server down (adjust `GPUS`, `VLLM_PORT`, and `--tensor-parallel-size` inside the script for your hardware):

```bash
# Text modality with LLMs
bash inference/text_opensource/text_inference_opensource.sh

# Visual modality with VLMs (time series rendered as line charts)
bash inference/vision_opensource/vision_inference_opensource.sh

# Mix modality with VLMs (text + chart interleaved)
bash inference/multimodal_opensource/multimodal_inference_opensource.sh
```

### Building the oracle

Inference outputs are written to `evaluation/results/<modality>/<dataset>_<model>/generated_answer.json`. Score every generated answer against the TSRBench ground truth and assemble the oracle files:

```bash
python evaluation/build_oracle.py
```

This writes `data/oracle_full.csv` (per-query correctness of every candidate: `task_type, file, line_idx, candidate, modality, score`) and `data/token_counts.json` (per-query token counts used for cost computation). To inspect a single model's per-task and overall accuracy, use:

```bash
python evaluation/evaluate.py --model Qwen/Qwen3-8B --modality text --workdir ./evaluation
```

## 🎯 Train and Evaluate TSRouter

Run the full pipeline (data construction → GNN training → evaluation):

```bash
python run_exp.py
```

The first run automatically generates all intermediate artifacts — query, task, modality, and model node embeddings (via a sentence-transformer) and `data/router_data.csv` — from the downloaded TSRBench data and the oracle built in the previous step. No prebuilt data ships with this repository.

Useful options:

```bash
python run_exp.py --skip_data                  # Reuse existing data/router_data.csv
python run_exp.py --scenario "Balance"         # "Performance First" | "Balance" | "Cost First"
python run_exp.py --alpha 0.7                  # Custom performance-cost trade-off (beta = 1 - alpha)
```

Notes:

- Training requires `data/oracle_full.csv`, generated in [Candidate Model Inference](#-candidate-model-inference) above. `data/token_counts.json` is optional — if absent, cost computation falls back to fixed token counts.
- The repository ships **no precomputed data**: the oracle comes from the inference step, and everything else (query/task/modality/model embeddings, `data/router_data.csv`) is generated automatically on the first `run_exp.py` run.

## 📖 Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{yu2026tsrouter,
  title={TSRouter: Dynamic Modality-Model Selection for Time Series Reasoning},
  author={Yu, Fangxu and Feng, Tao and Min, Dehai and Cheng, Lu and Liu, Ge and Zhou, Tianyi},
  booktitle={Conference on Language Modeling (COLM)},
  year={2026}
}
```
