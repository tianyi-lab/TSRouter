# TSRouter: Dynamic Modality-Model Selection for Time Series Reasoning

Official implementation of **[TSRouter: Dynamic Modality-Model Selection for Time Series Reasoning](https://github.com/tianyi-lab/TSRouter)** (COLM 2026).

TSRouter is a graph-based dynamic routing framework that jointly selects the best **modality** (text / visual / mix) and **model** (LLM or VLM) for each time series reasoning query.

LLMs and VLMs have complementary strengths on time series data: LLMs read time series as text sequences and preserve exact numerical detail, while VLMs capture global patterns by visualizing time series but may lose fine-grained information. Models also differ widely in task-specific expertise and inference cost. TSRouter constructs a heterogeneous graph over **task, query, modality, and model** nodes to contextualize the interactions among query characteristics, modality attributes, and model capabilities, and formulates routing as a candidate-scoring problem: each modality-model pair is evaluated based on user-defined performance-cost preferences to select the optimal candidate.

Across four distinct time series reasoning tasks, TSRouter substantially outperforms diverse routing baselines (16%–46% relative improvement), generalizes zero-shot to unseen models and novel tasks, and preserves high performance while reducing computational overhead through cost-aware optimization.

## Repository Structure

```
├── run_exp.py                     # Entry point: data construction + GNN training + evaluation
├── model/
│   ├── ts_router.py               # TSRouter: 4-partite heterogeneous graph router
│   └── graph_nn.py                # GNN components: HGTConv encoder-decoder, data formulation
├── data_processing/
│   ├── sample_datasets.py         # Sample queries from the time series benchmarks
│   ├── construct_router_data.py   # Build router training data from oracle evaluations
│   ├── compute_ts_features.py     # Time series statistical features + task node features
│   ├── llm_engine.py              # Candidate evaluation via OpenAI-compatible APIs
│   └── utils.py                   # Embedding utilities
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

## Datasets

Place the raw benchmarks under `datasets/` at the repository root:

```
datasets/
├── TSRBench/
├── TimeSeriesExam/
├── TSQA/
└── TSAQA/
```

For example, TSRBench can be downloaded with:

```bash
pip install gdown
gdown 'https://drive.google.com/uc?id=1J8KFaeuypeS8cSKIUKl9002MY3Rk9Iyj' -O datasets/TSRBench.zip
unzip datasets/TSRBench.zip -d datasets/
```

## Usage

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
- If you want to re-collect oracle scores yourself (e.g., for new models), set `use_real_api: true` in `configs/config.yaml` and provide an API key via the `api_key` field or the `OPENROUTER_API_KEY` environment variable (any OpenAI-compatible endpoint works via `api_base_url`).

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
