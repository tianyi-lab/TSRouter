"""
Compute TS statistical features and task node features for tripartite GNN.
Run this once after construct_router_data.py to generate:
  data/ts_stat_features.npy    (Q x 8)  — per-query TS statistics
  data/task_node_features.npy  (4 x D)  — per-task-category text embedding
  data/task_type_indices.npy   (Q,)     — task category index for each query
"""
import os, sys
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(__file__))
from sample_datasets import sample_all_datasets
from utils import get_embedding

TS_STAT_DIM = 8   # must match graph_nn.py


def _ts_stat_features(timeseries):
    """
    Extract 8 statistical features from a (possibly multi-variate) timeseries.
    timeseries: list of lists (multi-series) or list of scalars (single series).
    Returns np.array of shape (TS_STAT_DIM,).
    """
    # Normalize to list-of-lists
    if not timeseries:
        return np.zeros(TS_STAT_DIM, dtype=np.float32)

    if not isinstance(timeseries[0], (list, tuple)):
        series_list = [timeseries]
    else:
        series_list = timeseries

    # Flatten all values
    all_vals = []
    for s in series_list:
        try:
            all_vals.extend([float(v) for v in s if v is not None])
        except (TypeError, ValueError):
            pass

    if not all_vals:
        return np.zeros(TS_STAT_DIM, dtype=np.float32)

    arr = np.array(all_vals, dtype=np.float32)
    n_series    = float(len(series_list))
    series_len  = float(len(series_list[0]) if series_list else 0)
    mean_val    = float(np.mean(arr))
    std_val     = float(np.std(arr))
    min_val     = float(np.min(arr))
    max_val     = float(np.max(arr))
    val_range   = max_val - min_val
    # trend: linear slope over flattened sequence, normalized by range
    if len(arr) > 1:
        x = np.arange(len(arr), dtype=np.float32)
        slope = float(np.polyfit(x, arr, 1)[0])
    else:
        slope = 0.0

    feat = np.array([
        np.log1p(n_series),        # log-scale for series count
        np.log1p(series_len),      # log-scale for series length
        mean_val,
        std_val,
        min_val,
        max_val,
        val_range,
        slope,
    ], dtype=np.float32)
    return feat


def compute_and_save(config):
    datasets_root = config["datasets_root"]
    seed          = config.get("random_seed", 42)
    data_dir      = os.path.dirname(config["saved_router_data_path"])
    os.makedirs(data_dir, exist_ok=True)

    print("Resampling datasets (same seed — no API calls)...")
    samples = sample_all_datasets(datasets_root, seed=seed)
    print(f"  {len(samples)} samples loaded.")

    # ── TS statistical features (800 x 8) ────────────────────────────────────
    print("Computing TS statistical features...")
    ts_feats = np.stack([_ts_stat_features(s.get("timeseries", [])) for s in samples])

    # Global normalisation (z-score per feature, clip outliers)
    mean = ts_feats.mean(axis=0)
    std  = ts_feats.std(axis=0) + 1e-8
    ts_feats_norm = np.clip((ts_feats - mean) / std, -5, 5).astype(np.float32)

    np.save(os.path.join(data_dir, "ts_stat_features.npy"), ts_feats_norm)
    print(f"  Saved ts_stat_features.npy  shape={ts_feats_norm.shape}")

    # ── Task node features (N_categories x dim) ──────────────────────────────
    task_categories = config["task_types"]     # macro categories, e.g. [perception, reasoning, prediction, decision_making]
    task_category_map = config.get("task_category_map", {})
    category_to_idx = {t: i for i, t in enumerate(task_categories)}

    # Comprehensive description for each macro category (following GraphRouter pattern)
    TASK_CATEGORY_DESCRIPTIONS = {
        "perception": (
            "The Perception task involves observing and describing the visual and statistical "
            "characteristics of time series data. The model must identify trends, seasonality, "
            "peaks, valleys, shape features, and overall patterns directly from the time series, "
            "without requiring deeper analytical reasoning."
        ),
        "reasoning": (
            "The Reasoning task encompasses multiple forms of analytical reasoning over time series "
            "data, including abductive reasoning (inferring likely causes), causal reasoning "
            "(discovering causal relationships between variables), deductive reasoning (applying "
            "logical rules to derive conclusions), etiological reasoning (identifying root causes), "
            "inductive reasoning (generalizing patterns from observations), numerical reasoning "
            "(performing mathematical computations), and temporal relation reasoning (analyzing "
            "temporal dependencies and orderings between events)."
        ),
        "prediction": (
            "The Prediction task requires the model to forecast future outcomes from time series "
            "data. This includes event prediction (predicting discrete future events or outcomes "
            "based on historical patterns) and time series forecasting (predicting future numerical "
            "values based on historical observations, identified trends, and statistical properties)."
        ),
        "decision_making": (
            "The Decision Making task involves making actionable decisions based on time series "
            "analysis. This includes qualitative decisions (clinical diagnoses, condition assessments, "
            "or domain-specific judgments based on pattern recognition) and quantitative decisions "
            "(trading strategies, threshold-based actions, or numerical optimization based on "
            "time series data analysis)."
        ),
    }

    cat_desc_texts = [TASK_CATEGORY_DESCRIPTIONS[cat] for cat in task_categories]

    print(f"Computing task node embeddings for {len(task_categories)} categories...")
    task_node_features = get_embedding(cat_desc_texts).astype(np.float32)
    np.save(os.path.join(data_dir, "task_node_features.npy"), task_node_features)
    print(f"  Saved task_node_features.npy  shape={task_node_features.shape}")

    # ── Task type index per query ───────────────────────────────────────────
    task_type_indices = np.array([
        category_to_idx.get(task_category_map.get(s["task_type"], s["task_type"]), 0)
        for s in samples
    ], dtype=np.int64)
    np.save(os.path.join(data_dir, "task_type_indices.npy"), task_type_indices)
    print(f"  Saved task_type_indices.npy   shape={task_type_indices.shape}")

    print("\nDone. Files saved to:", data_dir)
    return ts_feats_norm, task_node_features, task_type_indices


if __name__ == "__main__":
    with open(os.path.join(os.path.dirname(__file__), "..", "configs", "config.yaml")) as f:
        import yaml
        config = yaml.safe_load(f)
    compute_and_save(config)
