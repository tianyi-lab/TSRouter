"""
Construct router training data for TS-Router.

For each (query, candidate) pair, we need:
  - query embedding
  - task description embedding
  - candidate = (modality, model) pair
  - effect score: how well this candidate performs on this query
  - cost: normalized cost of using this candidate

Two modes:
  1. Simulated (use_real_api=False): principled heuristic scores based on
     known strengths/weaknesses of modality-model combinations.
  2. Real API (use_real_api=True): call actual LLM/VLM API via OpenRouter
     and score responses against ground truth.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import random

from utils import get_embedding, savepkl, loadjson
from sample_datasets import sample_all_datasets


def _ts_stat_description(sample):
    """Append a concise natural-language TS stat summary to the query text."""
    ts = sample.get("timeseries", [])
    if not ts:
        return ""
    series_list = [ts] if not isinstance(ts[0], list) else ts
    n_series = len(series_list)
    series_len = len(series_list[0]) if series_list else 0
    all_vals = []
    for s in series_list:
        try:
            all_vals.extend([float(v) for v in s if v is not None])
        except (TypeError, ValueError):
            pass
    if not all_vals:
        return ""
    arr = np.array(all_vals, dtype=np.float32)
    mean_v = float(np.mean(arr))
    std_v  = float(np.std(arr))
    min_v  = float(np.min(arr))
    max_v  = float(np.max(arr))
    trend  = "upward" if (len(arr) > 1 and float(np.polyfit(
        np.arange(len(arr), dtype=np.float32), arr, 1)[0]) > 0) else "downward"
    ch = "channel" if n_series == 1 else "channels"
    return (f"\n[Time series: {n_series} {ch}, length {series_len}. "
            f"Mean={mean_v:.2f}, std={std_v:.2f}, "
            f"range=[{min_v:.2f}, {max_v:.2f}], trend: {trend}.]")


def build_candidate_list(model_desc, split_filter="adopted"):
    """
    Build valid (modality, model) candidates, optionally filtered by split.

    Args:
        model_desc: model descriptions dict with LLMs and VLMs sections
        split_filter: "adopted" for main candidates, "ood" for OOD, None for all

    Returns list of dicts with keys: name, modality, model, model_type, feature, cost
    """
    candidates = []

    for model_name, info in model_desc["LLMs"].items():
        if split_filter and info.get("split", "adopted") != split_filter:
            continue
        candidates.append({
            "name": f"text|{model_name}",
            "modality": "text",
            "model": model_name,
            "model_type": "LLM",
            "feature": f"[Text modality] {info['feature']}",
            "input_price": info["input_price"],
            "output_price": info["output_price"],
        })

    mod_desc = {
        "text": "[Text modality] Processing time series as numerical text. ",
        "visual": "[Visual modality] Processing time series as plotted chart images. ",
        "mix": "[Mix modality] Processing time series as both numerical text and chart images. ",
    }
    for model_name, info in model_desc["VLMs"].items():
        if split_filter and info.get("split", "adopted") != split_filter:
            continue
        for modality in info.get("modalities", ["visual", "mix"]):
            candidates.append({
                "name": f"{modality}|{model_name}",
                "modality": modality,
                "model": model_name,
                "model_type": "VLM",
                "feature": f"{mod_desc[modality]}{info['feature']}",
                "input_price": info["input_price"] * (1.5 if modality in ["visual", "mix"] else 1.0),
                "output_price": info["output_price"],
            })

    return candidates


MODALITY_NAMES = ["text", "visual", "mix"]

MODALITY_DESCRIPTIONS = {
    "text": (
        "Pure numerical tabular encoding. A structured sequence of floating-point tokens "
        "representing exact measured quantities, decimals, timestamps, and arithmetic "
        "operands. Optimized for digit-level precision, statistical calculation, algebraic "
        "manipulation, and quantitative comparison without any perceptual or spatial content."
    ),
    "visual": (
        "Rasterized line chart rendered as pixel-based imagery. A bitmap photograph depicting "
        "curves, axes, gridlines, and color-coded trajectories. Leverages spatial cognition, "
        "gestalt perception, shape silhouette matching, slope estimation, and optical anomaly "
        "detection through convolutional feature extraction over the canvas."
    ),
    "mix": (
        "Dual-channel multimodal fusion of heterogeneous signals. Simultaneously ingests a "
        "symbolic numeric transcript alongside a rendered graphical snapshot, enabling "
        "cross-referencing between discrete token-level arithmetic and continuous pixel-level "
        "geometric interpretation. Supports verification, calibration, and complementary "
        "evidence aggregation across representational formats."
    ),
}


def compute_modality_embeddings(data_dir):
    """Compute and save modality node embeddings (3, D)."""
    texts = [MODALITY_DESCRIPTIONS[m] for m in MODALITY_NAMES]
    embeddings = get_embedding(texts).astype(np.float32)
    path = os.path.join(data_dir, "modality_embeddings.npy")
    np.save(path, embeddings)
    print(f"  Saved modality_embeddings.npy  shape={embeddings.shape}")
    return embeddings


def compute_model_embeddings(model_desc, data_dir, split_filter="adopted"):
    """Compute and save model node embeddings (N_models, D).

    Returns (embeddings, model_names) where model_names is the ordered list.
    """
    model_names = []
    model_texts = []
    for name, info in model_desc["LLMs"].items():
        if split_filter and info.get("split", "adopted") != split_filter:
            continue
        model_names.append(name)
        model_texts.append(info["feature"])
    for name, info in model_desc["VLMs"].items():
        if split_filter and info.get("split", "adopted") != split_filter:
            continue
        model_names.append(name)
        model_texts.append(info["feature"])

    embeddings = get_embedding(model_texts).astype(np.float32)
    path = os.path.join(data_dir, "model_embeddings.npy")
    np.save(path, embeddings)
    print(f"  Saved model_embeddings.npy  shape={embeddings.shape}  models={model_names}")
    return embeddings, model_names


def save_candidate_decomposition(candidates, data_dir, split_filter="adopted"):
    """Save candidate → (modality_idx, model_idx) decomposition.

    Builds the model order from adopted models (LLMs first, then VLMs).
    Returns (decomposition array, model_names list).
    """
    # Build model name order (same as compute_model_embeddings)
    # We derive it from candidates to stay consistent
    seen_models = []
    for c in candidates:
        if c["model"] not in seen_models:
            seen_models.append(c["model"])

    modality_to_idx = {m: i for i, m in enumerate(MODALITY_NAMES)}
    model_to_idx = {m: i for i, m in enumerate(seen_models)}

    decomp = np.array([
        [modality_to_idx[c["modality"]], model_to_idx[c["model"]]]
        for c in candidates
    ], dtype=np.int64)

    path = os.path.join(data_dir, "candidate_decomposition.npy")
    np.save(path, decomp)
    print(f"  Saved candidate_decomposition.npy  shape={decomp.shape}")
    for i, c in enumerate(candidates):
        print(f"    [{i}] {c['name']} → modality={decomp[i,0]}, model={decomp[i,1]}")
    return decomp, seen_models


def simulate_effect_score(task_type, modality, model_type, model_name, ts_length, rng):
    """
    Simulate a performance score for a (task, modality, model) combination.

    Based on principled heuristics:
    - Anomaly detection: visual modality helps (visual patterns), VLMs benefit
    - Classification: text modality with large LLMs can be strong; visual helps with shape-based tasks
    - Forecasting: text modality preserves numerical precision; mix can help
    - Causal reasoning: text modality preferred (numerical analysis); large models better
    - Perception: visual modality strongly preferred (trend/shape recognition)
    - Decision making: mix modality best (combines numerical + visual context)
    """

    # Base scores by (task_type, modality) — wide gaps for clear routing signal
    # Covers all 25 original task types across TSRBench, TimeSeriesExam, TSQA, TSAQA
    task_modality_base = {
        # ── TSRBench: Perception ──
        ("perception", "text"): 0.25, ("perception", "visual"): 0.85, ("perception", "mix"): 0.75,
        # ── TSRBench: Decision ──
        ("qualitative_decision", "text"): 0.40, ("qualitative_decision", "visual"): 0.50, ("qualitative_decision", "mix"): 0.82,
        ("quantitative_decision", "text"): 0.65, ("quantitative_decision", "visual"): 0.40, ("quantitative_decision", "mix"): 0.72,
        # ── TSRBench: Prediction ──
        ("event_prediction", "text"): 0.60, ("event_prediction", "visual"): 0.45, ("event_prediction", "mix"): 0.70,
        ("time_series_forecasting", "text"): 0.80, ("time_series_forecasting", "visual"): 0.35, ("time_series_forecasting", "mix"): 0.55,
        # ── TSRBench: Reasoning (text-heavy tasks) ──
        ("abductive_reasoning", "text"): 0.72, ("abductive_reasoning", "visual"): 0.30, ("abductive_reasoning", "mix"): 0.50,
        ("causal_reasoning", "text"): 0.78, ("causal_reasoning", "visual"): 0.30, ("causal_reasoning", "mix"): 0.50,
        ("deductive_reasoning", "text"): 0.75, ("deductive_reasoning", "visual"): 0.28, ("deductive_reasoning", "mix"): 0.48,
        ("etiological_reasoning", "text"): 0.74, ("etiological_reasoning", "visual"): 0.30, ("etiological_reasoning", "mix"): 0.50,
        ("inductive_reasoning", "text"): 0.73, ("inductive_reasoning", "visual"): 0.32, ("inductive_reasoning", "mix"): 0.52,
        ("numerical_reasoning", "text"): 0.80, ("numerical_reasoning", "visual"): 0.25, ("numerical_reasoning", "mix"): 0.48,
        ("temporal_relation_reasoning", "text"): 0.76, ("temporal_relation_reasoning", "visual"): 0.35, ("temporal_relation_reasoning", "mix"): 0.55,
        # ── TimeSeriesExam ──
        ("pattern_recognition", "text"): 0.30, ("pattern_recognition", "visual"): 0.82, ("pattern_recognition", "mix"): 0.75,
        ("anomaly_detection", "text"): 0.30, ("anomaly_detection", "visual"): 0.75, ("anomaly_detection", "mix"): 0.85,
        ("similarity_analysis", "text"): 0.40, ("similarity_analysis", "visual"): 0.78, ("similarity_analysis", "mix"): 0.80,
        ("noise_understanding", "text"): 0.55, ("noise_understanding", "visual"): 0.65, ("noise_understanding", "mix"): 0.75,
        ("causality_analysis", "text"): 0.75, ("causality_analysis", "visual"): 0.32, ("causality_analysis", "mix"): 0.52,
        # ── TSQA ──
        ("classification", "text"): 0.50, ("classification", "visual"): 0.70, ("classification", "mix"): 0.80,
        ("forecasting", "text"): 0.80, ("forecasting", "visual"): 0.35, ("forecasting", "mix"): 0.55,
        ("imputation", "text"): 0.78, ("imputation", "visual"): 0.30, ("imputation", "mix"): 0.52,
        ("open_ended_qa", "text"): 0.50, ("open_ended_qa", "visual"): 0.55, ("open_ended_qa", "mix"): 0.70,
        # ── TSAQA ──
        ("characterization", "text"): 0.60, ("characterization", "visual"): 0.50, ("characterization", "mix"): 0.70,
        ("temporal_relationship", "text"): 0.70, ("temporal_relationship", "visual"): 0.35, ("temporal_relationship", "mix"): 0.55,
        ("comparison", "text"): 0.40, ("comparison", "visual"): 0.75, ("comparison", "mix"): 0.80,
        ("data_transformation", "text"): 0.75, ("data_transformation", "visual"): 0.30, ("data_transformation", "mix"): 0.50,
    }

    base = task_modality_base.get((task_type, modality), 0.40)

    # Task-specific model bonuses grouped by task category.
    # Text-strong tasks → large LLMs win; visual-strong tasks → large VLMs win;
    # mix-strong tasks → large VLMs + large LLMs competitive.
    text_strong_tasks = {
        "causal_reasoning", "deductive_reasoning", "etiological_reasoning",
        "inductive_reasoning", "numerical_reasoning", "abductive_reasoning",
        "temporal_relation_reasoning", "causality_analysis",
        "forecasting", "time_series_forecasting", "imputation",
        "temporal_relationship", "data_transformation", "quantitative_decision",
    }
    visual_strong_tasks = {
        "perception", "pattern_recognition", "similarity_analysis",
        "anomaly_detection", "comparison", "noise_understanding",
    }
    mix_strong_tasks = {
        "qualitative_decision", "classification", "event_prediction",
        "open_ended_qa", "characterization",
    }

    if task_type in text_strong_tasks:
        bonus_map = {"qwen3-32b": 0.10, "qwen3-8b": 0.06}
    elif task_type in visual_strong_tasks:
        bonus_map = {
            "llama-4-scout-17b-16e-instruct": 0.09,
            "qwen3-vl-32b-instruct": 0.07,
            "qwen3-vl-8b-instruct": 0.04,
        }
    elif task_type in mix_strong_tasks:
        bonus_map = {
            "llama-4-scout-17b-16e-instruct": 0.08,
            "qwen3-vl-32b-instruct": 0.06,
            "qwen3-32b": 0.05,
        }
    else:
        bonus_map = {}
    base += bonus_map.get(model_name, 0.0)

    # VLM bonus when using visual/mix modality
    if model_type == "VLM" and modality in ["visual", "mix"]:
        base += 0.05

    # Small models penalized on long time series text
    if modality == "text" and ts_length > 100:
        base -= 0.08

    # Add small noise (σ=0.03 to keep signal dominant)
    noise = rng.gauss(0, 0.03)
    score = np.clip(base + noise, 0.01, 1.0)

    return round(score, 4)


def compute_cost(candidate, input_tokens=500, output_tokens=200):
    """Compute raw cost for a candidate given token counts."""
    input_cost = candidate["input_price"] * input_tokens / 1_000_000
    output_cost = candidate["output_price"] * output_tokens / 1_000_000
    return input_cost + output_cost


def _load_token_counts(data_dir):
    """Load per-query token counts from token_counts.json.

    Returns dict: { "candidate|task_type|line_idx": [input_tokens, output_tokens] }
    Returns None if file not found.
    """
    path = os.path.join(data_dir, "token_counts.json")
    if not os.path.exists(path):
        print(f"  WARNING: {path} not found, using fixed token counts")
        return None
    with open(path) as f:
        return json.load(f)


def _load_oracle_scores(oracle_csv_path, candidate_names):
    """
    Load effect scores from oracle_full.csv.

    Returns dict: {(source_file, line_idx, candidate_name): score}
    """
    oracle_df = pd.read_csv(oracle_csv_path)
    # Filter to only the candidates we care about
    oracle_df = oracle_df[oracle_df["candidate"].isin(candidate_names)]

    scores = {}
    for _, row in oracle_df.iterrows():
        key = (row["file"], int(row["line_idx"]), row["candidate"])
        scores[key] = float(row["score"])

    print(f"  Loaded {len(scores)} oracle scores for {len(candidate_names)} candidates")
    return scores


def construct_router_data(config):
    """Main function to construct router training data."""
    datasets_root = config["datasets_root"]
    model_desc_path = config["model_descriptions_path"]
    save_path = config["saved_router_data_path"]
    candidate_emb_path = config["candidate_embedding_path"]
    seed = config.get("random_seed", 42)
    oracle_csv_path = config.get("oracle_csv_path", "data/oracle_full.csv")

    rng = random.Random(seed)
    np.random.seed(seed)

    # 1. Sample from datasets
    print("=" * 60)
    print("Step 1: Sampling from datasets")
    print("=" * 60)
    samples = sample_all_datasets(datasets_root, seed=seed)

    # 2. Build candidate list (adopted only)
    print("\n" + "=" * 60)
    print("Step 2: Building candidate list")
    print("=" * 60)
    model_desc = loadjson(model_desc_path)
    candidates = build_candidate_list(model_desc, split_filter="adopted")
    print(f"Total candidates (modality x model): {len(candidates)}")
    for c in candidates:
        print(f"  {c['name']} ({c['model_type']})")

    # 3. Compute candidate embeddings
    print("\n" + "=" * 60)
    print("Step 3: Computing embeddings")
    print("=" * 60)
    candidate_features = [c["feature"] for c in candidates]
    candidate_embeddings = get_embedding(candidate_features)
    print(f"Candidate embeddings shape: {candidate_embeddings.shape}")
    savepkl(candidate_embeddings, candidate_emb_path)
    print(f"Saved candidate embeddings to {candidate_emb_path}")

    # 3b. Compute modality, model, and decomposition for 4-partite graph
    data_dir = os.path.dirname(save_path)
    os.makedirs(data_dir, exist_ok=True)
    print("\nComputing modality and model embeddings for 4-partite graph...")
    compute_modality_embeddings(data_dir)
    compute_model_embeddings(model_desc, data_dir, split_filter="adopted")
    save_candidate_decomposition(candidates, data_dir)

    # 4. Compute query and task embeddings
    print("\n" + "=" * 60)
    print("Step 4: Building router data")
    print("=" * 60)

    rows = []
    batch_size = 64
    num_candidates = len(candidates)
    candidate_names = [c["name"] for c in candidates]

    all_queries = [(s["query"][:] + _ts_stat_description(s)) for s in samples]
    all_task_descs = [s["task_description"] for s in samples]

    print(f"Computing query embeddings for {len(all_queries)} queries...")
    query_embeddings = []
    for i in range(0, len(all_queries), batch_size):
        batch = all_queries[i:i+batch_size]
        emb = get_embedding(batch)
        query_embeddings.append(emb)
    query_embeddings = np.concatenate(query_embeddings, axis=0)
    print(f"Query embeddings shape: {query_embeddings.shape}")

    print(f"Computing task description embeddings...")
    task_desc_embeddings = []
    for i in range(0, len(all_task_descs), batch_size):
        batch = all_task_descs[i:i+batch_size]
        emb = get_embedding(batch)
        task_desc_embeddings.append(emb)
    task_desc_embeddings = np.concatenate(task_desc_embeddings, axis=0)

    # Load actual token counts for per-query cost computation
    token_counts = _load_token_counts(data_dir)

    # Save embeddings as .npy files
    np.save(os.path.join(data_dir, "query_embeddings.npy"), query_embeddings)
    np.save(os.path.join(data_dir, "task_desc_embeddings.npy"), task_desc_embeddings)
    print(f"Saved embeddings to {data_dir}/query_embeddings.npy and task_desc_embeddings.npy")

    # 5. Load effect scores from oracle_full.csv
    print("\n" + "=" * 60)
    print("Step 5: Loading effect scores from oracle")
    print("=" * 60)
    oracle_scores = _load_oracle_scores(oracle_csv_path, candidate_names)

    missing_count = 0
    print(f"Building rows for {len(samples)} queries x {num_candidates} candidates...")

    # First pass: compute raw costs for all (query, candidate) pairs
    raw_costs_by_task = {}  # task_type -> list of raw costs
    raw_cost_matrix = []    # (q_idx, c_idx) -> raw_cost
    for q_idx, sample in enumerate(samples):
        task_type = sample["task_type"]
        line_idx = sample.get("line_idx", -1)
        row_costs = []
        for c_idx, cand in enumerate(candidates):
            # Look up actual token counts
            if token_counts is not None:
                tc_key = f"{cand['name']}|{task_type}|{line_idx}"
                tc = token_counts.get(tc_key)
                if tc is not None:
                    input_tokens, output_tokens = tc
                else:
                    input_tokens, output_tokens = 500, 200
            else:
                input_tokens, output_tokens = 500, 200

            raw_cost = compute_cost(cand, input_tokens, output_tokens)
            row_costs.append(raw_cost)
            raw_costs_by_task.setdefault(task_type, []).append(raw_cost)
        raw_cost_matrix.append(row_costs)

    # Compute per-task normalization stats
    task_cost_stats = {}
    for task_type, costs in raw_costs_by_task.items():
        min_c = min(costs)
        max_c = max(costs)
        cost_range = max_c - min_c if max_c > min_c else 1.0
        task_cost_stats[task_type] = (min_c, cost_range)
        print(f"  Cost stats [{task_type}]: min={min_c:.6f}, max={max_c:.6f}, range={cost_range:.6f}")

    # Second pass: build rows with per-task normalized costs
    for q_idx, sample in enumerate(samples):
        source_file = sample.get("source_file", "")
        line_idx = sample.get("line_idx", -1)
        task_type = sample["task_type"]
        min_c, cost_range = task_cost_stats[task_type]

        for c_idx, cand in enumerate(candidates):
            key = (source_file, line_idx, cand["name"])
            effect = oracle_scores.get(key, None)
            if effect is None:
                missing_count += 1
                effect = 0.0  # default for missing scores

            norm_cost = (raw_cost_matrix[q_idx][c_idx] - min_c) / cost_range

            rows.append({
                "task_type": task_type,
                "task_description": sample["task_description"],
                "query": sample["query"][:300],
                "query_idx": q_idx,
                "domain": sample["domain"],
                "candidate": cand["name"],
                "modality": cand["modality"],
                "model": cand["model"],
                "model_type": cand["model_type"],
                "effect": effect,
                "cost": norm_cost,
            })

    if missing_count > 0:
        print(f"  WARNING: {missing_count} missing oracle scores (defaulted to 0.0)")

    df = pd.DataFrame(rows)
    df.to_csv(save_path, index=False)
    print(f"\nSaved router data: {len(df)} rows to {save_path}")
    print(f"  Queries: {len(samples)}")
    print(f"  Candidates: {num_candidates}")
    print(f"  Rows: {len(samples)} x {num_candidates} = {len(df)}")

    return df


def _compute_real_effect_scores(config, samples, candidates):
    """
    Call real LLM/VLM APIs to evaluate each (query, candidate) pair.

    Returns dict: {(q_idx, c_idx): score}
    """
    from llm_engine import TSEvaluator

    api_key = config.get("api_key") or os.environ.get("OPENROUTER_API_KEY", "")
    base_url = config.get("api_base_url", "https://openrouter.ai/api/v1")
    max_workers = config.get("api_max_workers", 8)
    max_tokens = config.get("api_max_tokens", 200)
    max_samples = config.get("max_api_samples", 0)  # 0 = all

    if not api_key:
        raise ValueError(
            "API key not found. Set 'api_key' in config or OPENROUTER_API_KEY env var."
        )

    evaluator = TSEvaluator(api_key=api_key, base_url=base_url)

    eval_samples = samples if max_samples == 0 else samples[:max_samples]
    if max_samples > 0 and len(samples) > max_samples:
        print(f"  [Real API] Limiting to {max_samples} samples (of {len(samples)})")

    print(f"\n{'='*60}")
    print(f"Real API Evaluation")
    print(f"  Samples: {len(eval_samples)}")
    print(f"  Candidates: {len(candidates)}")
    print(f"  Total API calls: {len(eval_samples) * len(candidates)}")
    print(f"  Base URL: {base_url}")
    print(f"  Workers: {max_workers}")
    print(f"{'='*60}")

    scores = evaluator.evaluate_batch(
        candidates=candidates,
        samples=eval_samples,
        max_workers=max_workers,
        max_tokens=max_tokens,
    )

    # For samples beyond max_api_samples, fall back to simulated scores
    if max_samples > 0 and len(samples) > max_samples:
        import random as rnd
        rng_fb = rnd.Random(config.get("random_seed", 42))
        for q_idx in range(max_samples, len(samples)):
            sample = samples[q_idx]
            for c_idx, cand in enumerate(candidates):
                scores[(q_idx, c_idx)] = simulate_effect_score(
                    task_type=sample["task_type"],
                    modality=cand["modality"],
                    model_type=cand["model_type"],
                    model_name=cand["model"],
                    ts_length=sample.get("ts_length", 50),
                    rng=rng_fb,
                )

    return scores


if __name__ == "__main__":
    import yaml
    config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "config.yaml")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    construct_router_data(config)
