"""
Real LLM/VLM evaluation engine for TS-Router.

Aligned with TSRBench reference evaluation scripts:
  - text:  inference/text_gpt/evaluate_gpt_text_models_gpt.py
  - text (abductive): inference/text_gpt/evaluate_gpt_abductive_gpt.py
  - vision: inference/vision_gpt/evaluate_gpt_vision_models_gpt.py
  - vision (abductive): inference/vision_gpt/evaluate_gpt_vision_abductive_gpt.py
  - mix:   inference/multimodal_gpt/evaluate_gpt_multimodal.py
  - mix (abductive): inference/multimodal_gpt/evaluate_gpt_abductive_multimodal.py

Key alignment details:
  - Text modality: full time series values (no downsampling), <ts><ts/> replacement
  - Text modality: build prompt with series names, choices, JSON format instruction
  - Visual modality: stacked subplot JPEG charts, series names info, choices
  - Mix modality: text representation (NO downsampling) + chart + choices
  - Structured JSON output via response_format (json_schema)
  - reasoning_effort="low" for all API calls
  - Abductive tasks: specialized basketball-data prompt format
"""

import os
import base64
import io
import re
import time
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Chart generation (aligned with vision/evaluate_gpt_vision_models_gpt.py)
# ─────────────────────────────────────────────────────────────────────────────

def _get_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_timeseries_to_base64(timeseries_data, series_names=None, task_type=None):
    """
    Generate a matplotlib time series chart and return as base64 JPEG.

    Aligned with reference: stacked subplots for multivariate,
    JPEG format, dpi=100, filters non-data series for specific task types.
    """
    if not timeseries_data:
        return None

    plt = _get_plt()
    hint = (task_type or "").lower()

    # Normalize to list-of-lists
    if not isinstance(timeseries_data[0], (list, np.ndarray)):
        all_series = [timeseries_data]
        if series_names is None:
            series_names = ["Series 1"]
    else:
        all_series = list(timeseries_data[:10])
        if series_names is None:
            series_names = [f"series_{i}" for i in range(len(all_series))]

    # Filter non-data series (aligned with reference)
    filtered_ts = []
    filtered_names = []
    for i, ts in enumerate(all_series):
        name = series_names[i] if i < len(series_names) else ""
        name_lower = name.strip().lower() if isinstance(name, str) else ""
        if "temporal" in hint and name_lower == "time stamps":
            continue
        if "etiological" in hint and name_lower == "time":
            continue
        filtered_ts.append(ts)
        filtered_names.append(name)

    if len(filtered_ts) == 0:
        filtered_ts = all_series
        filtered_names = list(series_names)

    try:
        if len(filtered_ts) == 1:
            fig, ax = plt.subplots(figsize=(5, 2))
            ax.plot(filtered_ts[0], linewidth=2, color="blue")
            ax.grid(True)
            if filtered_names:
                ax.set_title(filtered_names[0], fontsize=10, fontweight="bold")
            ax.set_xlabel("Time / Index")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        else:
            fig, axes = plt.subplots(len(filtered_ts), 1,
                                     figsize=(6, len(filtered_ts) * 2.2))
            if not isinstance(axes, np.ndarray):
                axes = np.array([axes])
            for i in range(len(filtered_ts)):
                axes[i].plot(filtered_ts[i])
                axes[i].grid(True, alpha=0.3)
                if i < len(filtered_names):
                    axes[i].set_ylabel(filtered_names[i], fontsize=9, fontweight="bold")
                axes[i].set_xlabel("Time / Index")
                axes[i].spines["top"].set_visible(False)
                axes[i].spines["right"].set_visible(False)

        buf = io.BytesIO()
        fig.savefig(buf, format="JPEG", dpi=100, bbox_inches="tight")
        plt.close(fig)
        return base64.b64encode(buf.getvalue()).decode("utf-8")
    except Exception:
        plt.close("all")
        return None


def plot_basketball_to_base64(sample):
    """
    Generate basketball win probability visualization for abductive reasoning.
    Aligned with vision/evaluate_gpt_vision_abductive_gpt.py.
    """
    plt = _get_plt()

    nts = sample.get("numerical_time_series", {})
    context = sample.get("context", {})
    if not nts or not context:
        return None

    try:
        team_a_hist = nts.get("wp_Team A", {}).get("history", [])
        team_a_fut = nts.get("wp_Team A", {}).get("future", [])
        team_b_hist = nts.get("wp_Team B", {}).get("history", [])
        team_b_fut = nts.get("wp_Team B", {}).get("future", [])

        team_a_wp = team_a_hist + team_a_fut
        team_b_wp = team_b_hist + team_b_fut
        critical_idx = len(team_a_hist)
        total_points = len(team_a_wp)

        fig, ax = plt.subplots(figsize=(12, 6))
        x_axis = list(range(total_points))

        ax.plot(x_axis[:critical_idx], team_a_hist, 'b-', linewidth=2,
                label='Team A Win Prob (History)', alpha=0.8)
        ax.plot(x_axis[critical_idx:], team_a_fut, 'b--', linewidth=2,
                label='Team A Win Prob (Future)', alpha=0.8)
        ax.plot(x_axis[:critical_idx], team_b_hist, 'r-', linewidth=2,
                label='Team B Win Prob (History)', alpha=0.8)
        ax.plot(x_axis[critical_idx:], team_b_fut, 'r--', linewidth=2,
                label='Team B Win Prob (Future)', alpha=0.8)

        ax.axvline(x=critical_idx, color='green', linestyle='--', linewidth=2,
                   alpha=0.7, label='Critical Moment')

        ax.set_xlim(0, total_points)
        ax.set_ylim(0, 1)
        ax.set_xlabel('Event Index', fontsize=11)
        ax.set_ylabel('Win Probability', fontsize=11)
        ax.set_title('Win Probability Evolution', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        buf = io.BytesIO()
        plt.savefig(buf, format='JPEG', dpi=100, bbox_inches='tight')
        plt.close(fig)
        return base64.b64encode(buf.getvalue()).decode("utf-8")
    except Exception:
        plt.close("all")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _format_choices(choices):
    """Format choices as 'A. ... B. ...' (aligned with reference)."""
    if not choices:
        return ""
    choice_text = "\n"
    if isinstance(choices, dict):
        for key in sorted(choices.keys()):
            choice_text += f"{key}. {choices[key]}\n"
    elif isinstance(choices, list):
        labels = ["A", "B", "C", "D", "E", "F", "G"]
        choice_text = "".join(f"{labels[i]}. {val}\n" for i, val in enumerate(choices))
    return choice_text


def _downsample_and_replace(question, timeseries):
    """
    Replace <ts><ts/> markers with time series values (no downsampling).
    Aligned with reference: evaluate_gpt_text_reasoning.py.
    """
    if not timeseries or "<ts><ts/>" not in question:
        return question

    prompt_parts = question.split("<ts><ts/>")
    result = prompt_parts[0]
    for ts in range(min(len(timeseries), len(prompt_parts) - 1)):
        if not isinstance(timeseries[0][0], float):
            cur_ts = ','.join([f"{i}" for i in timeseries[ts]])
        else:
            cur_ts = ','.join([f"{i:.2f}" for i in timeseries[ts]])
        result += f"{cur_ts}" + prompt_parts[ts + 1]
    return result


def _format_timeseries_as_text(timeseries, series_names=None):
    """
    Format time series as text representation (NO downsampling).
    Aligned with multimodal reference: "Name: [v1, v2, ...]" per series.
    """
    if not timeseries:
        return ""

    # Normalize to list-of-lists
    if not isinstance(timeseries[0], (list, np.ndarray)):
        all_series = [timeseries]
        if series_names is None:
            series_names = ["Series 1"]
    else:
        all_series = list(timeseries[:10])
        if series_names is None:
            series_names = [f"Series {i+1}" for i in range(len(all_series))]

    text_parts = []
    for i, ts in enumerate(all_series):
        name = series_names[i] if i < len(series_names) else f"Series {i+1}"
        if len(ts) > 0 and isinstance(ts[0], float):
            values_str = ', '.join([f"{v:.2f}" for v in ts])
        else:
            values_str = ', '.join([f"{v}" for v in ts])
        text_parts.append(f"{name}: [{values_str}]")
    return "\n".join(text_parts)


def _build_abductive_text_prompt(sample):
    """
    Build the text prompt for abductive reasoning tasks.
    Aligned with evaluate_gpt_abductive_gpt.py.
    """
    context = sample.get("context", {})
    nts = sample.get("numerical_time_series", {})
    question = sample["query"]
    choices = sample.get("choices", [])

    history_events = context.get("history_events", [])
    history_times = context.get("history_times", [])
    future_events = context.get("future_events", [])
    future_times = context.get("future_times", [])

    all_times = history_times + future_times
    team_a_wp = nts.get("wp_Team A", {}).get("history", []) + \
                nts.get("wp_Team A", {}).get("future", [])
    team_b_wp = nts.get("wp_Team B", {}).get("history", []) + \
                nts.get("wp_Team B", {}).get("future", [])

    past_events_text = "Past Events (History):\n"
    for t, e in zip(history_times, history_events):
        past_events_text += f"- {t}: {e}\n"

    future_events_text = "Future Events:\n"
    for t, e in zip(future_times, future_events):
        future_events_text += f"- {t}: {e}\n"

    timeseries_text = "\nTime Series Data (Win Probability):\n"
    timeseries_text += "Time | Team A Win Prob | Team B Win Prob\n"
    timeseries_text += "-" * 60 + "\n"
    for i, t in enumerate(all_times):
        if i < len(team_a_wp) and i < len(team_b_wp):
            timeseries_text += f"{t} | {team_a_wp[i]:.3f} | {team_b_wp[i]:.3f}\n"

    labels = ["A", "B", "C", "D", "E", "F"]
    choice_text = "\nOptions:\n"
    for i, c in enumerate(choices):
        if i < len(labels):
            choice_text += f"{labels[i]}. {c}\n"

    prompt = (
        "You are an expert in basketball game analysis. Your task is to perform abductive reasoning.\n"
        "Given a sequence of past events, future events, and corresponding time series data from a game, "
        "determine the most plausible event that occurred in between to link them.\n\n"
        "--- CONTEXT ---\n"
        f"{past_events_text.strip()}\n"
        "\n... [A CRITICAL EVENT HAPPENED HERE] ...\n\n"
        f"{future_events_text.strip()}\n\n"
        f"{timeseries_text.strip()}\n\n"
        "--- TASK ---\n"
        f"{question}\n"
        f"{choice_text.strip()}\n\n"
        'Based on the context, events, and time series data, what is the most likely event that happened? '
        'Please respond with a JSON object containing your reasoning and answer: '
        '{"reasoning": "your step-by-step thinking", "answer": "X"}.'
    )
    return prompt


# ─────────────────────────────────────────────────────────────────────────────
# JSON schema definitions (aligned with reference)
# ─────────────────────────────────────────────────────────────────────────────

SCHEMA_WITH_REASONING = {
    "type": "json_schema",
    "json_schema": {
        "name": "chronological_order",
        "schema": {
            "type": "object",
            "properties": {
                "reasoning": {
                    "type": "string",
                    "description": "Step-by-step reasoning process",
                },
                "answer": {
                    "type": "string",
                    "description": "Final answer as a single letter",
                },
            },
            "required": ["reasoning", "answer"],
        },
    },
}

SCHEMA_VISION_REASONING = {
    "type": "json_schema",
    "json_schema": {
        "name": "chronological_order",
        "schema": {
            "type": "object",
            "properties": {
                "reasoning": {
                    "type": "string",
                    "description": "Step-by-step reasoning process",
                },
                "answer": {
                    "type": "string",
                    "description": "Final answer as a single letter",
                },
            },
            "required": ["reasoning", "answer"],
        },
    },
}

SCHEMA_ANSWER_ONLY = {
    "type": "json_schema",
    "json_schema": {
        "name": "chronological_order",
        "schema": {
            "type": "object",
            "properties": {
                "reasoning": {
                    "type": "string",
                    "description": "Step-by-step reasoning process",
                },
                "answer": {
                    "type": "string",
                    "description": "Final answer as a single letter",
                },
            },
            "required": ["reasoning", "answer"],
        },
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# API client
# ─────────────────────────────────────────────────────────────────────────────

class TSEvaluator:
    """
    Evaluates LLM/VLM candidates on time series queries via real API calls.

    Aligned with TSRBench reference evaluation scripts.
    """

    def __init__(self, api_key: str, base_url: str, max_retries: int = 3,
                 retry_delay: float = 2.0):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    # ── low-level API call ────────────────────────────────────────────────────

    def _call_api(self, model_id: str, messages: list,
                  response_format=None) -> str:
        """
        Call the API with retry logic, aligned with reference scripts.
        Returns response text or ''.
        """
        for attempt in range(self.max_retries):
            try:
                kwargs = dict(
                    model=model_id,
                    messages=messages,
                    response_format=response_format or SCHEMA_WITH_REASONING,
                )
                if "qwen3" in model_id.lower():
                    kwargs["extra_body"] = {"chat_template_kwargs": {"thinking": False}}
                resp = self.client.chat.completions.create(**kwargs)
                content = resp.choices[0].message.content
                if content is None:
                    return ""
                if isinstance(content, dict):
                    content = json.dumps(content)
                # Strip markdown code block wrapper if present
                content = content.strip()
                if content.startswith("```"):
                    content = re.sub(r"^```(?:json)?\s*", "", content)
                    content = re.sub(r"\s*```$", "", content)
                return content.strip()
            except Exception as e:
                err_str = str(e)
                if attempt < self.max_retries - 1:
                    wait = self.retry_delay * (2 ** attempt)
                    print(f"    [Retry {attempt+1}] {model_id}: {err_str[:80]} — waiting {wait:.1f}s")
                    time.sleep(wait)
                else:
                    print(f"    [Failed] {model_id}: {err_str[:120]}")
                    return ""
        return ""

    # ── TEXT modality ─────────────────────────────────────────────────────────

    def call_text(self, model_id: str, sample: dict, max_tokens: int = 256) -> str:
        """
        Text-only call aligned with reference evaluate_gpt_text_models_gpt.py.

        Handles three data formats:
          - Format A (perception/TimeSeriesExam): choices embedded in question,
            has <ts><ts/> markers → replace with full values (no downsampling)
          - Format B (decision/prediction/reasoning): separate choices and
            series_names → build prompt with markers, then replace
          - Format C (abductive): basketball data → specialized prompt
        """
        if sample.get("is_abductive"):
            prompt = _build_abductive_text_prompt(sample)
            messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
            return self._call_api(model_id, messages,
                                  response_format=SCHEMA_WITH_REASONING)

        question = sample["query"]
        timeseries = sample.get("timeseries") or []
        choices = sample.get("choices", [])
        series_names = sample.get("series_names", [])

        # Format B: has separate choices and series_names
        if choices and series_names:
            # Add time series names with <ts><ts/> markers
            ts_prompt = " Here are the time series"
            for name in series_names:
                ts_prompt += f""" '{name}': <ts><ts/>. """
            question += ts_prompt

            # Add choices and instruction
            choice_text = _format_choices(choices)
            question += " Select from the options below:" + choice_text + '\nProvide your reasoning and answer in JSON format: {"reasoning": "your step-by-step thinking", "answer": "X"}'
        elif choices and not series_names:
            # Format B variant: has choices but no series names (e.g. numerical_reasoning)
            # Embed timeseries inline
            if timeseries:
                ts_prompt = " Here are the time series: <ts><ts/>. "
                question += ts_prompt
            choice_text = _format_choices(choices)
            question += " Select from the options below:" + choice_text + '\nProvide your reasoning and answer in JSON format: {"reasoning": "your step-by-step thinking", "answer": "X"}'
        else:
            # Format A — question already has <ts><ts/> and choices embedded
            # Still need JSON instruction so API accepts json_schema response_format
            question += '\nProvide your reasoning and answer in JSON format: {"reasoning": "your step-by-step thinking", "answer": "X"}'

        # Replace <ts><ts/> with time series values
        question = _downsample_and_replace(question, timeseries)

        messages = [{"role": "user", "content": [{"type": "text", "text": question}]}]
        return self._call_api(model_id, messages,
                              response_format=SCHEMA_WITH_REASONING)

    # ── VISUAL modality ───────────────────────────────────────────────────────

    def call_visual(self, model_id: str, sample: dict, max_tokens: int = 256) -> str:
        """
        Visual-only call aligned with reference evaluate_gpt_vision_models_gpt.py.

        Generates JPEG chart and sends with question text (no inline ts values).
        """
        if sample.get("is_abductive"):
            return self._call_visual_abductive(model_id, sample, max_tokens)

        timeseries = sample.get("timeseries") or []
        if not timeseries:
            return self.call_text(model_id, sample, max_tokens)

        question = sample["query"]
        choices = sample.get("choices", [])
        series_names = sample.get("series_names", [])
        task_type = sample.get("task_type", "")

        img_b64 = plot_timeseries_to_base64(timeseries, series_names or None, task_type)
        if not img_b64:
            return self.call_text(model_id, sample, max_tokens)

        # Build prompt (aligned with reference)
        if choices and series_names:
            # Format B: add series names info and choices
            series_info = ("The time series in the image correspond to: "
                           + ", ".join(series_names) + ".\n\n")
            choice_text = _format_choices(choices)
            full_prompt = (
                series_info + question
                + "\n\nSelect from the options below:" + choice_text
                + "\nOutput your very short reasoning process without reflection "
                "(less than **2048** tokens) and final answer as a single letter "
                "(e.g., A, B, C, D) in json format."
            )
        elif choices:
            # Has choices but no series names
            choice_text = _format_choices(choices)
            full_prompt = (
                question
                + "\n\nSelect from the options below:" + choice_text
                + "\nOutput your very short reasoning process without reflection "
                "(less than **2048** tokens) and final answer as a single letter "
                "(e.g., A, B, C, D) in json format."
            )
        else:
            # Format A: choices embedded in question, strip <ts><ts/> markers
            full_prompt = question.replace("<ts><ts/>", "[see image]")
            full_prompt += '\nOutput your very short reasoning process without reflection (less than **2048** tokens) and final answer as a single letter (e.g., A, B, C, D) in json format.'

        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": full_prompt},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
            ],
        }]
        return self._call_api(model_id, messages,
                              response_format=SCHEMA_VISION_REASONING)

    def _call_visual_abductive(self, model_id, sample, max_tokens):
        """Visual call for abductive reasoning: basketball chart."""
        img_b64 = plot_basketball_to_base64(sample)
        if not img_b64:
            return self.call_text(model_id, sample, max_tokens)

        context = sample.get("context", {})
        question = sample["query"]
        choices = sample.get("choices", [])

        history_events = context.get("history_events", [])
        history_times = context.get("history_times", [])
        future_events = context.get("future_events", [])
        future_times = context.get("future_times", [])

        past_events_text = "Past Events (History):\n"
        for t, e in zip(history_times, history_events):
            past_events_text += f"- {t}: {e}\n"
        future_events_text = "Future Events:\n"
        for t, e in zip(future_times, future_events):
            future_events_text += f"- {t}: {e}\n"

        labels = ["A", "B", "C", "D", "E", "F"]
        choices_text = "\nOptions:\n"
        for i, c in enumerate(choices):
            if i < len(labels):
                choices_text += f"{labels[i]}. {c}\n"

        prompt = (
            "You are an expert in basketball game analysis. Your task is to perform abductive reasoning.\n"
            "Given a sequence of past events, future events, and corresponding time series data from a game, "
            "determine the most plausible event that occurred in between to link them.\n\n"
            "--- CONTEXT ---\n"
            f"{past_events_text.strip()}\n"
            "\n... [A CRITICAL EVENT HAPPENED HERE] ...\n\n"
            f"{future_events_text.strip()}\n\n"
            "The image shows the win probability time series for both teams over the course of events. "
            "The vertical line marks the critical moment.\n\n"
            "--- TASK ---\n"
            f"{question}\n"
            f"{choices_text.strip()}\n\n"
            'Based on the context, events, and time series data in the image, what is the most likely event '
            'that happened? Please respond with a JSON object containing your reasoning and answer: '
            '{"reasoning": "your step-by-step thinking", "answer": "X"}.'
        )

        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
            ],
        }]
        return self._call_api(model_id, messages,
                              response_format=SCHEMA_VISION_REASONING)

    # ── MIX modality ──────────────────────────────────────────────────────────

    def call_mix(self, model_id: str, sample: dict, max_tokens: int = 256) -> str:
        """
        Mix call aligned with reference evaluate_gpt_multimodal.py.
        Sends BOTH text representation of time series AND chart image.
        """
        if sample.get("is_abductive"):
            return self._call_mix_abductive(model_id, sample, max_tokens)

        timeseries = sample.get("timeseries") or []
        if not timeseries:
            return self.call_text(model_id, sample, max_tokens)

        question = sample["query"]
        choices = sample.get("choices", [])
        series_names = sample.get("series_names", [])
        task_type = sample.get("task_type", "")

        img_b64 = plot_timeseries_to_base64(timeseries, series_names or None, task_type)
        if not img_b64:
            return self.call_text(model_id, sample, max_tokens)

        # Text representation (NO downsampling, aligned with reference)
        text_ts = _format_timeseries_as_text(timeseries, series_names or None)

        # Strip <ts><ts/> markers from question for mix mode
        clean_question = question.replace("<ts><ts/>", "").strip()

        # Format choices
        choice_text = _format_choices(choices) if choices else ""

        # Build prompt (aligned with evaluate_gpt_multimodal.py)
        prompt = f"""You are provided with time series data in BOTH text format and visual format (image).

**Text Representation:**
{text_ts}

**Question:**
{clean_question}

**Options:**
{choice_text}

Analyze the time series using both the numerical data and the visualization. Provide your answer in JSON format: {{"answer": "X"}} without any other reasoning process.**"""

        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
            ],
        }]
        return self._call_api(model_id, messages,
                              response_format=SCHEMA_ANSWER_ONLY)

    def _call_mix_abductive(self, model_id, sample, max_tokens):
        """Mix call for abductive reasoning: text table + basketball chart."""
        img_b64 = plot_basketball_to_base64(sample)
        if not img_b64:
            return self.call_text(model_id, sample, max_tokens)

        context = sample.get("context", {})
        nts = sample.get("numerical_time_series", {})
        question = sample["query"]
        choices = sample.get("choices", [])

        history_events = context.get("history_events", [])
        history_times = context.get("history_times", [])
        future_events = context.get("future_events", [])
        future_times = context.get("future_times", [])

        all_times = history_times + future_times
        team_a_wp = nts.get("wp_Team A", {}).get("history", []) + \
                    nts.get("wp_Team A", {}).get("future", [])
        team_b_wp = nts.get("wp_Team B", {}).get("history", []) + \
                    nts.get("wp_Team B", {}).get("future", [])

        past_events_text = "Past Events (History):\n"
        for t, e in zip(history_times, history_events):
            past_events_text += f"- {t}: {e}\n"
        future_events_text = "Future Events:\n"
        for t, e in zip(future_times, future_events):
            future_events_text += f"- {t}: {e}\n"

        timeseries_text = "\nTime Series Data (Win Probability):\n"
        timeseries_text += "Time | Team A Win Prob | Team B Win Prob\n"
        timeseries_text += "-" * 60 + "\n"
        for i, t in enumerate(all_times):
            if i < len(team_a_wp) and i < len(team_b_wp):
                timeseries_text += f"{t} | {team_a_wp[i]:.3f} | {team_b_wp[i]:.3f}\n"

        labels = ["A", "B", "C", "D", "E", "F"]
        choices_text = "\nOptions:\n"
        for i, c in enumerate(choices):
            if i < len(labels):
                choices_text += f"{labels[i]}. {c}\n"

        prompt = (
            "You are an expert in basketball game analysis. Your task is to perform abductive reasoning.\n"
            "Given a sequence of past events, future events, and corresponding time series data from a game, "
            "determine the most plausible event that occurred in between to link them.\n\n"
            "--- CONTEXT ---\n"
            f"{past_events_text.strip()}\n"
            "\n... [A CRITICAL EVENT HAPPENED HERE] ...\n\n"
            f"{future_events_text.strip()}\n\n"
            f"{timeseries_text.strip()}\n\n"
            "The accompanying image also shows the win probability time series for both teams. "
            "The solid lines represent history, dashed lines represent future, and the vertical green line "
            "marks the critical moment.\n\n"
            "--- TASK ---\n"
            f"{question}\n"
            f"{choices_text.strip()}\n\n"
            'Based on the context, events, time series data (both in text and visual format), what is the most '
            'likely event that happened? Please respond with a JSON object containing your reasoning and answer: '
            '{"reasoning": "your step-by-step thinking", "answer": "X"}.'
        )

        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
            ],
        }]
        return self._call_api(model_id, messages,
                              response_format=SCHEMA_WITH_REASONING)

    # ── scoring (aligned with evaluate_tsmllm_models.py / evaluate_MCQ2) ────

    def score_response(self, response, ground_truth: str,
                       task_type: str) -> float:
        """
        Score a model response against ground truth.
        Aligned with evaluate_tsmllm_models.py evaluate_MCQ2.

        Returns 1.0 (correct) or 0.0 (wrong).
        """
        # Ensure response is a string
        if isinstance(response, dict):
            generated_answer = response
        elif isinstance(response, list):
            if len(response) == 0:
                return 0.0
            response = str(response[0])
            generated_answer = self._parse_json_response(response)
        elif not isinstance(response, str):
            response = str(response)
            generated_answer = self._parse_json_response(response)
        else:
            generated_answer = self._parse_json_response(response)

        # Extract answer from parsed result
        if isinstance(generated_answer, dict):
            answer_idx = str(generated_answer.get("answer", ""))
        elif isinstance(generated_answer, str):
            # Parsing failed — try regex to extract answer letter from raw text
            m = re.search(r'"answer"\s*:\s*"([^"]*)', generated_answer)
            if m:
                answer_idx = m.group(1).strip()
            else:
                answer_idx = generated_answer
        else:
            return 0.0

        answer_idx = answer_idx.replace(',', '').replace('$', '').replace(' ', '').replace("*", "").replace("(", "").replace(")", "").replace("<answer>", "").replace("</answer>", "").strip()

        if len(answer_idx) == 0:
            return 0.0
        if answer_idx[0].lower() == str(ground_truth).lower():
            return 1.0
        else:
            return 0.0

    @staticmethod
    def _parse_json_response(text: str):
        """Parse JSON from model response with multiple fallbacks."""
        cleaned = text.replace("```json\n", "").replace("```", "").strip()
        # 1. Try json.loads (strict)
        try:
            return json.loads(cleaned)
        except Exception:
            pass
        # 2. Try eval (handles Python dict syntax)
        try:
            return eval(cleaned)
        except Exception:
            pass
        # 3. Try to fix common malformations and re-parse
        #    e.g. {"answer": "B)} → {"answer": "B"}
        fixed = re.sub(
            r'"answer"\s*:\s*"([A-Fa-f])[^"]*$',
            r'"answer": "\1"}',
            cleaned,
        )
        if fixed != cleaned:
            try:
                return json.loads(fixed)
            except Exception:
                pass
        # 4. Return raw string — caller will use regex fallback
        return cleaned

    # ── main evaluation entry point ───────────────────────────────────────────

    def evaluate_candidate(self, candidate: dict, sample: dict,
                           max_tokens: int = 200) -> float:
        """
        Evaluate a (modality, model) candidate on a sample query.

        Args:
            candidate: dict with 'model', 'modality' keys
            sample:    dict with 'query', 'answer', 'timeseries', 'task_type'
                       and optionally 'choices', 'series_names', 'is_abductive'

        Returns:
            effect score in [0, 1]
        """
        model_id = candidate["model"]
        modality = candidate["modality"]

        if modality == "text":
            response = self.call_text(model_id, sample, max_tokens)
        elif modality == "visual":
            response = self.call_visual(model_id, sample, max_tokens)
        else:  # mix
            response = self.call_mix(model_id, sample, max_tokens)

        if not response:
            return 0.0

        return self.score_response(response, sample.get("answer", ""),
                                   sample["task_type"])

    # ── batch evaluation ──────────────────────────────────────────────────────

    def evaluate_batch(self, candidates: list, samples: list,
                       max_workers: int = 8,
                       max_tokens: int = 200) -> dict:
        """
        Evaluate all (candidate, sample) pairs concurrently.

        Returns:
            dict mapping (sample_idx, candidate_idx) -> score
        """
        tasks = [
            (q_idx, c_idx, cand, sample)
            for q_idx, sample in enumerate(samples)
            for c_idx, cand in enumerate(candidates)
        ]

        total = len(tasks)
        results = {}
        completed = 0

        print(f"  Evaluating {total} (query, candidate) pairs with {max_workers} workers...")

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_key = {
                executor.submit(
                    self.evaluate_candidate, cand, sample, max_tokens
                ): (q_idx, c_idx)
                for q_idx, c_idx, cand, sample in tasks
            }

            for future in as_completed(future_to_key):
                key = future_to_key[future]
                try:
                    score = future.result()
                except Exception as e:
                    print(f"    [Error] key={key}: {e}")
                    score = 0.0
                results[key] = score
                completed += 1
                if completed % 10 == 0 or completed == total:
                    print(f"  Progress: {completed}/{total} ({100*completed/total:.1f}%)")

        return results


# ─────────────────────────────────────────────────────────────────────────────
# Quick smoke test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os

    api_key = os.getenv("OPENROUTER_API_KEY", "")
    base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

    if not api_key:
        print("Set OPENROUTER_API_KEY env var to test.")
    else:
        evaluator = TSEvaluator(api_key=api_key, base_url=base_url)
        # Test Format A sample (choices embedded in question)
        test_sample = {
            "query": "This is the time series data: <ts><ts/>. Is there an anomaly?\nA. Yes\nB. No",
            "answer": "A",
            "timeseries": [[1.0, 3.0, 2.0, 8.0, 2.0, 3.0, 1.0, 2.0]],
            "task_type": "anomaly_detection",
        }
        resp = evaluator.call_text("qwen3-8b", test_sample)
        print(f"Text response: {resp}")
