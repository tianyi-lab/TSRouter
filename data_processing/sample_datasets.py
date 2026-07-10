"""
Sample time series QA data from all datasets and unify into a common format.

Sources (excluding TSRSuite):
  - TSRBench: 12 JSONL files (perception, decision, prediction, reasoning)
  - TimeSeriesExam: 1 JSONL file (5 categories)
  - TSQA: 4 CSV groups (anomaly, classification, forecasting, open-ended)
  - TSAQA: 1 parquet file (6 task types)

Unified format per sample:
  - task_type: str (anomaly_detection, classification, forecasting, causal_reasoning, perception, decision_making)
  - task_description: str (human-readable description of the task)
  - query: str (the question text, including embedded time series)
  - answer: str (ground truth answer)
  - domain: str (application domain)
  - ts_length: int (length of time series, for features)
  - timeseries: list (raw time series values, for visual/mix modality chart generation)
"""

import os
import json
import random
import re
import pandas as pd
import numpy as np


TASK_DESCRIPTIONS = {
    # TSRBench tasks (original file names)
    "perception": "Perceive and describe observable characteristics of the time series such as trends, seasonality, peaks, and shape features.",
    "qualitative_decision": "Make qualitative clinical or domain decisions based on time series patterns, such as ECG diagnosis or condition assessment.",
    "quantitative_decision": "Make quantitative decisions based on numerical analysis of time series data, such as trading strategies or threshold-based actions.",
    "event_prediction": "Predict future events or discrete outcomes based on historical time series patterns and contextual information.",
    "time_series_forecasting": "Predict future numerical values of the time series based on historical observations and identified trends.",
    "abductive_reasoning": "Infer the most likely explanation or cause for observed time series patterns through abductive reasoning.",
    "causal_reasoning": "Discover and analyze causal relationships between multiple time series variables through causal inference.",
    "deductive_reasoning": "Apply logical rules and domain knowledge to deduce conclusions from time series observations.",
    "etiological_reasoning": "Identify root causes and origins of observed phenomena in time series data through etiological analysis.",
    "inductive_reasoning": "Generalize patterns and rules from specific time series observations through inductive inference.",
    "numerical_reasoning": "Perform numerical computations and quantitative analysis on time series values to answer mathematical questions.",
    "temporal_relation_reasoning": "Analyze temporal relationships, orderings, and dependencies between events or patterns in time series.",
    # TimeSeriesExam tasks (original category names)
    "pattern_recognition": "Recognize and classify patterns, shapes, and recurring motifs in time series data.",
    "anomaly_detection": "Detect anomalies or abnormal patterns in the given time series data, identifying whether anomalies exist and where they occur.",
    "similarity_analysis": "Analyze and compare similarity between time series segments or sequences.",
    "noise_understanding": "Understand and characterize noise properties, signal-to-noise ratios, and data quality in time series.",
    "causality_analysis": "Analyze causal relationships and Granger causality between time series variables.",
    # TSQA tasks
    "classification": "Classify the given time series into predefined categories based on temporal patterns, shapes, and statistical properties.",
    "forecasting": "Predict future values or trends of the time series based on historical observations and identified patterns.",
    "imputation": "Impute or reconstruct missing values in time series data based on surrounding context and patterns.",
    "open_ended_qa": "Answer open-ended analytical questions about time series data involving various reasoning and interpretation tasks.",
    # TSAQA tasks (original names)
    "characterization": "Characterize statistical properties, distributions, and key features of time series data.",
    "temporal_relationship": "Analyze temporal relationships and temporal dependencies between multiple time series or events.",
    "comparison": "Compare multiple time series segments, identifying differences, similarities, and relative properties.",
    "data_transformation": "Apply mathematical transformations to time series data and reason about the resulting changes.",
}


def _normalize_timeseries(ts_data):
    """Normalize timeseries to a flat list or list-of-lists format."""
    if not ts_data:
        return []

    def _to_float(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    # Already a flat list of numbers/strings
    if not isinstance(ts_data[0], list):
        values = [_to_float(v) for v in ts_data[:500]]
        return [v for v in values if v is not None]
    # List of lists (multivariate)
    result = []
    for ch in ts_data[:5]:
        values = [_to_float(v) for v in ch[:500]]
        result.append([v for v in values if v is not None])
    return result


def _extract_numbers_from_text(text, max_values=200):
    """Extract numeric sequence from text as fallback timeseries."""
    numbers = re.findall(r'-?\d+\.?\d*', text)
    values = []
    for n in numbers:
        try:
            values.append(float(n))
        except ValueError:
            pass
    return values[:max_values]


def _make_sample(task_type, query, answer, domain, ts_data=None, ts_len=0):
    """Create a unified sample dict. Keep timeseries as-is (no normalization)."""
    if ts_data:
        timeseries = ts_data
    else:
        timeseries = _extract_numbers_from_text(query)
    if not ts_len and timeseries:
        ts_len = len(timeseries) if not isinstance(timeseries[0], list) else len(timeseries[0])
    return {
        "task_type": task_type,
        "task_description": TASK_DESCRIPTIONS.get(task_type, f"Analyze and answer questions about {task_type.replace('_', ' ')} in time series data."),
        "query": query[:2000],
        "answer": str(answer)[:500],
        "domain": domain,
        "ts_length": ts_len,
        "timeseries": timeseries,
    }


# ─────────────────────────────────────────────────────────────────────────────
# TSRBench: sample from EVERY JSONL file individually
# ─────────────────────────────────────────────────────────────────────────────

def sample_tsrbench(datasets_root, seed=42):
    """Load ALL samples from all 12 TSRBench JSONL files (no subsampling)."""
    samples = []
    base = os.path.join(datasets_root, "TSRBench")

    # Each file → (relative path, task_type)
    file_specs = [
        ("perception/perception.jsonl",                      "perception"),
        ("decision/qualitative_decision.jsonl",              "qualitative_decision"),
        ("decision/quantitative_decision.jsonl",             "quantitative_decision"),
        ("prediction/event_prediction.jsonl",                "event_prediction"),
        ("prediction/time_series_forecasting.jsonl",         "time_series_forecasting"),
        ("reasoning/abductive_reasoning.jsonl",              "abductive_reasoning"),
        ("reasoning/causal_reasoning.jsonl",                 "causal_reasoning"),
        ("reasoning/deductive_reasoning.jsonl",              "deductive_reasoning"),
        ("reasoning/etiological_reasoning.jsonl",            "etiological_reasoning"),
        ("reasoning/inductive_reasoning.jsonl",              "inductive_reasoning"),
        ("reasoning/numerical_reasoning.jsonl",              "numerical_reasoning"),
        ("reasoning/temporal_relation_reasoning.jsonl",      "temporal_relation_reasoning"),
    ]

    for rel_path, task_type in file_specs:
        fpath = os.path.join(base, rel_path)
        if not os.path.exists(fpath):
            print(f"  [TSRBench] Missing: {rel_path}")
            continue

        pool = []
        source_file = os.path.basename(rel_path)  # e.g. "perception.jsonl"
        with open(fpath, 'r') as f:
            for line_idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue

                # Handle different key formats across TSRBench files
                question = entry.get("question", "")
                extra_fields = {}

                if not question:
                    # abductive_reasoning uses "multiple_choice_question"
                    mcq = entry.get("multiple_choice_question", {})
                    if isinstance(mcq, dict):
                        question = mcq.get("question", "")
                        extra_fields["choices"] = mcq.get("choices", [])
                        extra_fields["mcq_answer"] = mcq.get("answer", "")
                    # Store context for abductive visual path
                    ctx = entry.get("context", {})
                    if isinstance(ctx, dict):
                        extra_fields["context"] = ctx
                        events = ctx.get("history_events", [])
                        if events:
                            question = "Events: " + "; ".join(events[-5:]) + "\n" + question
                if not question:
                    continue

                # Extract choices and series_names for all task types
                if "choices" in entry and not extra_fields.get("choices"):
                    extra_fields["choices"] = entry["choices"]
                if "name_of_series" in entry:
                    extra_fields["series_names"] = entry["name_of_series"]

                # Handle different timeseries formats
                ts_data = entry.get("timeseries", [])
                if not ts_data:
                    # abductive_reasoning uses "numerical_time_series"
                    nts = entry.get("numerical_time_series", {})
                    if isinstance(nts, dict):
                        extra_fields["numerical_time_series"] = nts
                        # Extract first series' history values
                        for key, val in nts.items():
                            if isinstance(val, dict) and "history" in val:
                                ts_data = val["history"]
                                break
                            elif isinstance(val, list):
                                ts_data = val
                                break

                ts_len = len(ts_data[0]) if ts_data and isinstance(ts_data[0], list) else len(ts_data) if ts_data else 0

                # Get answer: prefer mcq_answer for abductive, then top-level answer
                answer = extra_fields.get("mcq_answer", "") or entry.get("answer", "")

                sample = _make_sample(
                    task_type=task_type,
                    query=question,
                    answer=answer,
                    domain=entry.get("domain", "General"),
                    ts_data=ts_data,
                    ts_len=ts_len,
                )
                # Track source for oracle_full.csv matching
                sample["source_file"] = source_file
                sample["line_idx"] = line_idx

                # Attach extra fields
                if extra_fields.get("choices"):
                    sample["choices"] = extra_fields["choices"]
                if extra_fields.get("series_names"):
                    sample["series_names"] = extra_fields["series_names"]
                if extra_fields.get("context"):
                    sample["context"] = extra_fields["context"]
                    sample["is_abductive"] = True
                if extra_fields.get("numerical_time_series"):
                    sample["numerical_time_series"] = extra_fields["numerical_time_series"]

                pool.append(sample)

        samples.extend(pool)
        print(f"  [TSRBench] {os.path.basename(rel_path)}: {len(pool)} → {task_type}")

    return samples


# ─────────────────────────────────────────────────────────────────────────────
# TimeSeriesExam: sample per category
# ─────────────────────────────────────────────────────────────────────────────

def sample_timeseriesexam(datasets_root, seed=42):
    """Sample from TimeSeriesExam, per category."""
    rng = random.Random(seed)
    samples = []
    fpath = os.path.join(datasets_root, "TimeSeriesExam", "timeseriesexam.jsonl")
    if not os.path.exists(fpath):
        return samples

    # Category → (task_type, n_samples)
    # Use original category names (snake_case) — no collapsing
    category_map = {
        "Pattern Recognition":  ("pattern_recognition",  80),
        "Anolmaly Detection":   ("anomaly_detection",    50),
        "Similarity Analysis":  ("similarity_analysis",  40),
        "Noise Understanding":  ("noise_understanding",  30),
        "Causality Analysis":   ("causality_analysis",   40),
    }

    pools = {}
    with open(fpath, 'r') as f:
        for line in f:
            entry = json.loads(line.strip())
            cat = entry.get("category", "unknown")
            if cat not in category_map:
                continue
            task_type = category_map[cat][0]
            ts_data = entry.get("timeseries", [])
            ts_len = len(ts_data[0]) if ts_data and isinstance(ts_data[0], list) else len(ts_data)

            if cat not in pools:
                pools[cat] = []
            pools[cat].append(_make_sample(
                task_type=task_type,
                query=entry["question"],
                answer=entry.get("answer", ""),
                domain=cat,
                ts_data=ts_data,
                ts_len=ts_len,
            ))

    for cat, (task_type, n_sample) in category_map.items():
        pool = pools.get(cat, [])
        k = min(n_sample, len(pool))
        if k > 0:
            samples.extend(rng.sample(pool, k))
            print(f"  [TimeSeriesExam] {cat}: {k}/{len(pool)} → {task_type}")

    return samples


# ─────────────────────────────────────────────────────────────────────────────
# TSQA: sample from each CSV
# ─────────────────────────────────────────────────────────────────────────────

def _parse_tsqa_row(row):
    """Parse the QA_list field from TSQA CSV rows."""
    qa_raw = str(row.get("QA_list", ""))
    domain = str(row.get("application_domain", "General"))

    try:
        if '"question"' in qa_raw:
            q_match = qa_raw.split('"question"')[1].split('"answer"')[0]
            q_text = q_match.strip().strip(':').strip().strip('"').strip(',').strip('"')
            a_match = qa_raw.split('"answer"')[1]
            a_text = a_match.strip().strip(':').strip().strip('"')
        else:
            q_text = qa_raw[:500]
            a_text = ""
    except Exception:
        q_text = qa_raw[:500]
        a_text = ""

    return q_text, a_text, domain


def sample_tsqa(datasets_root, seed=42):
    """Sample from TSQA CSV files."""
    rng = random.Random(seed)
    samples = []
    base = os.path.join(datasets_root, "TSQA")

    # (relative path, task_type, n_samples, nrows_to_read)
    # Use original file-based task names — no collapsing
    file_specs = [
        ("Anomaly_Detection/anomaly_detection.csv",                                      "anomaly_detection", 100, 3000),
        ("Classification/classification.csv",                                             "classification",    100, 3000),
        ("Forecasting+Imputation/Forecasting+Imputation_1/forecasting_imputation1.csv",   "forecasting",        80, 3000),
        ("Forecasting+Imputation/Forecasting+Imputation_2/forecasting_imputation2.csv",   "imputation",         80, 3000),
        ("Open_Ended_QA/open_ended_QA.csv",                                               "open_ended_qa",     100, 3000),
    ]

    for rel_path, task_type, n_sample, nrows in file_specs:
        fpath = os.path.join(base, rel_path)
        if not os.path.exists(fpath):
            print(f"  [TSQA] Missing: {rel_path}")
            continue

        df = pd.read_csv(fpath, nrows=nrows)
        pool = []
        for _, row in df.iterrows():
            q_text, a_text, domain = _parse_tsqa_row(row)
            if not q_text or len(q_text) < 20:
                continue

            # Use task_type from CSV if available and recognized
            actual_task = task_type
            csv_task = str(row.get("task_type", "")).strip().lower().replace(" ", "_")
            if csv_task and csv_task in TASK_DESCRIPTIONS:
                actual_task = csv_task

            pool.append(_make_sample(
                task_type=actual_task,
                query=q_text,
                answer=a_text,
                domain=domain,
            ))

        k = min(n_sample, len(pool))
        if k > 0:
            picked = rng.sample(pool, k)
            samples.extend(picked)
            print(f"  [TSQA] {os.path.basename(rel_path)}: {k}/{len(pool)} → {task_type}")

    return samples


# ─────────────────────────────────────────────────────────────────────────────
# TSAQA: sample from parquet
# ─────────────────────────────────────────────────────────────────────────────

def sample_tsaqa(datasets_root, seed=42):
    """Sample from TSAQA train.parquet."""
    rng = random.Random(seed)
    samples = []
    fpath = os.path.join(datasets_root, "TSAQA", "train.parquet")
    if not os.path.exists(fpath):
        return samples

    df = pd.read_parquet(fpath)

    # TSAQA task → task_type, n_samples
    # Use original task names — no collapsing
    task_map = {
        "classification":         ("classification",         80),
        "anomaly_detection":      ("anomaly_detection",      80),
        "characterization":       ("characterization",       70),
        "temporal_relationship":  ("temporal_relationship",  70),
        "comparison":             ("comparison",             60),
        "data_transformation":    ("data_transformation",    60),
    }

    for tsaqa_task, (task_type, n_sample) in task_map.items():
        sub = df[df["task"] == tsaqa_task]
        if len(sub) == 0:
            continue

        # Sample from the dataframe first, then build sample dicts
        k = min(n_sample, len(sub))
        picked_df = sub.sample(n=k, random_state=seed)

        for _, row in picked_df.iterrows():
            question = str(row.get("question", ""))
            answer = str(row.get("answer", ""))
            domain = str(row.get("domain", "General"))

            # TSAQA has input_ts field with actual timeseries
            ts_data = row.get("input_ts", None)
            if ts_data is not None:
                if isinstance(ts_data, (list, np.ndarray)):
                    timeseries = _normalize_timeseries(list(ts_data))
                else:
                    timeseries = _extract_numbers_from_text(question)
            else:
                timeseries = _extract_numbers_from_text(question)

            ts_len = len(timeseries) if timeseries and not isinstance(timeseries[0], list) else 0

            samples.append({
                "task_type": task_type,
                "task_description": TASK_DESCRIPTIONS.get(task_type, f"Analyze and answer questions about {task_type.replace('_', ' ')} in time series data."),
                "query": question[:2000],
                "answer": answer[:500],
                "domain": domain,
                "ts_length": ts_len,
                "timeseries": timeseries,
            })

        print(f"  [TSAQA] {tsaqa_task}: {k}/{len(sub)} → {task_type}")

    return samples


# ─────────────────────────────────────────────────────────────────────────────
# OOD task samplers (targeted single-task)
# ─────────────────────────────────────────────────────────────────────────────

def sample_tsqa_imputation(datasets_root, n_samples=80, seed=42):
    """Sample only imputation queries from TSQA (Forecasting+Imputation_2)."""
    rng = random.Random(seed)
    fpath = os.path.join(
        datasets_root, "TSQA",
        "Forecasting+Imputation", "Forecasting+Imputation_2",
        "forecasting_imputation2.csv",
    )
    if not os.path.exists(fpath):
        print(f"  [TSQA] Missing: {fpath}")
        return []

    df = pd.read_csv(fpath, nrows=3000)
    pool = []
    for _, row in df.iterrows():
        q_text, a_text, domain = _parse_tsqa_row(row)
        if not q_text or len(q_text) < 20:
            continue
        pool.append(_make_sample(
            task_type="imputation",
            query=q_text,
            answer=a_text,
            domain=domain,
        ))

    k = min(n_samples, len(pool))
    picked = rng.sample(pool, k) if k > 0 else []
    print(f"  [TSQA-Imputation] sampled {k}/{len(pool)}")
    return picked


def sample_tsaqa_classification(datasets_root, n_samples=80, seed=42):
    """Sample only classification queries from TSAQA train.parquet."""
    fpath = os.path.join(datasets_root, "TSAQA", "train.parquet")
    if not os.path.exists(fpath):
        print(f"  [TSAQA] Missing: {fpath}")
        return []

    df = pd.read_parquet(fpath)
    sub = df[df["task"] == "classification"]
    if len(sub) == 0:
        return []

    k = min(n_samples, len(sub))
    picked_df = sub.sample(n=k, random_state=seed)

    samples = []
    for _, row in picked_df.iterrows():
        question = str(row.get("question", ""))
        answer = str(row.get("answer", ""))
        domain = str(row.get("domain", "General"))

        ts_data = row.get("input_ts", None)
        if ts_data is not None and isinstance(ts_data, (list, np.ndarray)):
            timeseries = _normalize_timeseries(list(ts_data))
        else:
            timeseries = _extract_numbers_from_text(question)

        ts_len = len(timeseries) if timeseries and not isinstance(timeseries[0], list) else 0
        samples.append(_make_sample(
            task_type="classification",
            query=question,
            answer=answer,
            domain=domain,
            ts_data=timeseries,
            ts_len=ts_len,
        ))

    print(f"  [TSAQA-Classification] sampled {k}/{len(sub)}")
    return samples


# ─────────────────────────────────────────────────────────────────────────────
# Main entry
# ─────────────────────────────────────────────────────────────────────────────

def sample_all_datasets(datasets_root, samples_per_task=None, seed=42):
    """Load all samples from TSRBench (full dataset, no subsampling)."""
    all_samples = []

    print("Sampling TSRBench (all 12 JSONL files)...")
    all_samples.extend(sample_tsrbench(datasets_root, seed))

    print(f"\nTotal samples: {len(all_samples)}")

    # Count per task
    from collections import Counter
    task_counts = Counter(s["task_type"] for s in all_samples)
    for t, c in sorted(task_counts.items()):
        print(f"  {t}: {c}")

    return all_samples


if __name__ == "__main__":
    samples = sample_all_datasets("../datasets", seed=42)
    print(f"\nSampled {len(samples)} total entries")
    for s in samples[:5]:
        ts = s.get("timeseries", [])
        ts_preview = ts[:3] if ts else []
        print(f"  [{s['task_type']}] {s['domain']}: {s['query'][:80]}... | ts_len={s['ts_length']}")
