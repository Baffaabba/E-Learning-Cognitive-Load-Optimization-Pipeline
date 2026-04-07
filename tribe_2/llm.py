"""
LLMAdvisor — qualitative layer for all 5 pipeline prompts.

Uses the exact system prompts from the spec to drive structured JSON
responses from an LLM backend (OpenAI or Anthropic).

Configuration via environment variables:
  OPENAI_API_KEY    — enables OpenAI backend (default, model: gpt-4o)
  ANTHROPIC_API_KEY — enables Anthropic backend (model: claude-3-5-sonnet)
  TRIBE_LLM_BACKEND — "openai" (default) | "anthropic"
  TRIBE_LLM_MODEL   — override the default model name

The system prompt in Prompt 1 (role definition) is used for all calls.
Prompts 2–5 form the user message for their respective methods.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

_log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# System prompt from spec (Prompt 1)
# ---------------------------------------------------------------------------
_SYSTEM_PROMPT = """You are a cognitive load analysis engine operating as part of an \
e-learning optimization pipeline. Your role is to:

1. Receive descriptions or feature vectors of educational content variants \
(video style, narration pace, text density, color contrast, animation complexity).

2. Interpret predicted neural activation patterns from TRIBE v2 across the ventral \
visual stream and auditory processing regions.

3. Map these activations to three cognitive metrics:
   - Intrinsic Load: complexity of the material itself
   - Extraneous Load: noise introduced by poor design choices
   - Germane Load: productive effort leading to schema formation

4. Return a structured JSON report scoring each content variant on a 0–100 scale \
per metric, with a ranked recommendation and specific design change suggestions.

Always ground your analysis in the predicted activation patterns. \
Do not speculate beyond what the neural data supports.

IMPORTANT: Always respond with valid JSON only. No markdown fences, no prose outside the JSON."""


class LLMAdvisor:
    """Wraps an LLM backend to generate structured cognitive load reports.

    Parameters
    ----------
    backend : str | None
        ``"openai"`` or ``"anthropic"``. If None, auto-detected from
        available environment variables.
    model : str | None
        Model name override. Default: ``gpt-4o`` (OpenAI) or
        ``claude-3-5-sonnet-20241022`` (Anthropic).
    temperature : float
        Sampling temperature (lower = more deterministic JSON output).
    """

    def __init__(
        self,
        backend: str | None = None,
        model: str | None = None,
        temperature: float = 0.2,
    ) -> None:
        self._backend = (
            backend
            or os.environ.get("TRIBE_LLM_BACKEND")
            or self._detect_backend()
        )
        self._model = model or os.environ.get("TRIBE_LLM_MODEL") or self._default_model()
        self._temperature = temperature
        _log.info(
            "LLMAdvisor initialised: backend=%s model=%s temperature=%s",
            self._backend,
            self._model,
            self._temperature,
        )

    # ------------------------------------------------------------------
    # Prompt 2 — Single variant analysis
    # ------------------------------------------------------------------

    def analyze_variant(
        self,
        content_meta: dict[str, Any],
        roi_means: dict[str, float],
        load_scores: dict[str, int],
    ) -> dict[str, Any]:
        """Prompt 2: Analyse one content variant and suggest design changes.

        Returns structured JSON with:
            overactivated_extraneous_regions, underactivated_germane_regions,
            intrinsic_load, extraneous_load, germane_load,
            design_recommendations (3 items).
        """
        user_msg = f"""Analyze the following e-learning content variant for cognitive load \
optimization using TRIBE v2 neural predictions.

CONTENT METADATA:
{json.dumps(content_meta, indent=2)}

TRIBE v2 ROI ACTIVATION SUMMARY (mean activations, fsaverage5):
{json.dumps({k: round(v, 4) for k, v in roi_means.items()}, indent=2)}

PRE-SCORED COGNITIVE LOAD (0–100 scale):
  Intrinsic Load:  {load_scores.get('intrinsic_load', 'N/A')}
  Extraneous Load: {load_scores.get('extraneous_load', 'N/A')}
  Germane Load:    {load_scores.get('germane_load', 'N/A')}
  Engagement:      {load_scores.get('engagement', 'N/A')}

TASK:
1. Identify which design elements are over-activating extraneous load regions \
(e.g., right superior temporal sulcus, precuneus).
2. Flag under-activated regions associated with schema formation \
(e.g., hippocampal adjacent areas, parahippocampal gyrus).
3. Return scores for: Intrinsic Load /100, Extraneous Load /100, Germane Load /100.
4. Recommend 3 specific design changes with predicted neural impact.

Return ONLY a JSON object with this exact schema:
{{
  "overactivated_extraneous_regions": ["region_name", ...],
  "underactivated_germane_regions": ["region_name", ...],
  "intrinsic_load": <int 0-100>,
  "extraneous_load": <int 0-100>,
  "germane_load": <int 0-100>,
  "engagement": <int 0-100>,
  "design_recommendations": [
    {{
      "change": "<specific design change>",
      "predicted_neural_impact": "<which ROI will change and how>",
      "expected_load_effect": "<which load dimension improves>"
    }}
  ]
}}"""
        return self._call(user_msg)

    # ------------------------------------------------------------------
    # Prompt 3 — A/B comparison
    # ------------------------------------------------------------------

    def compare_variants(
        self,
        variant_a: dict[str, Any],
        variant_b: dict[str, Any],
        comparison_result: dict[str, Any],
        objective: str,
    ) -> dict[str, Any]:
        """Prompt 3: Declare winner, explain neural reasoning, suggest hybrid.

        Parameters
        ----------
        variant_a, variant_b : dict
            Each should have keys ``meta`` and ``roi_means``.
        comparison_result : dict
            Output of ``ABComparisonEngine.compare()``.
        """
        user_msg = f"""You are comparing two e-learning content variants using TRIBE v2 \
neural predictions to determine which will produce superior learning outcomes.

VARIANT A:
Metadata: {json.dumps(variant_a.get('meta', {}), indent=2)}
ROI Activations: {json.dumps({k: round(v, 4) for k, v in variant_a.get('roi_means', {}).items()}, indent=2)}

VARIANT B:
Metadata: {json.dumps(variant_b.get('meta', {}), indent=2)}
ROI Activations: {json.dumps({k: round(v, 4) for k, v in variant_b.get('roi_means', {}).items()}, indent=2)}

TARGET LEARNING OBJECTIVE: {objective}

QUANTITATIVE COMPARISON (pre-computed):
{json.dumps(comparison_result, indent=2)}

ANALYSIS TASKS:
1. Compare activation patterns across attentional networks \
(dorsal attention network vs. default mode network). \
Higher DMN activation = mind-wandering = poor engagement.
2. Identify which variant better activates working memory regions \
(dorsolateral prefrontal cortex).
3. Identify which variant produces more balanced bilateral auditory cortex \
activation, indicating cleaner audio processing.
4. Declare a winner with a confidence score (0–100%) and explain the neural reasoning.
5. Suggest a "hybrid" design pulling the best elements of each.

Return ONLY a JSON object with this schema:
{{
  "winner": "A" | "B" | "tie",
  "confidence_pct": <int 0-100>,
  "attentional_network_analysis": "<2-3 sentences>",
  "working_memory_analysis": "<2-3 sentences>",
  "auditory_processing_analysis": "<2-3 sentences>",
  "neural_reasoning_summary": "<paragraph>",
  "hybrid_design_suggestions": [
    {{
      "element": "<design element from which variant>",
      "source_variant": "A" | "B",
      "rationale": "<neural basis>"
    }}
  ]
}}"""
        return self._call(user_msg)

    # ------------------------------------------------------------------
    # Prompt 4 — Learner profile personalization
    # ------------------------------------------------------------------

    def adapt_for_learner(
        self,
        baseline_roi_means: dict[str, float],
        adjusted_roi_means: dict[str, float],
        learner_profile: dict[str, str],
        overload_risk_regions: list[str],
        preferred_modality: str,
        baseline_content_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Prompt 4: Generate a content adaptation plan for a specific learner."""
        user_msg = f"""Using TRIBE v2 zero-shot prediction capability, adapt the following \
content recommendation for a specific learner profile.

BASELINE CONTENT: {json.dumps(baseline_content_meta or {}, indent=2)}

BASELINE TRIBE v2 ROI PREDICTIONS (average population):
{json.dumps({k: round(v, 4) for k, v in baseline_roi_means.items()}, indent=2)}

LEARNER PROFILE:
{json.dumps(learner_profile, indent=2)}

ESTIMATED ADJUSTED ACTIVATIONS FOR THIS PROFILE:
{json.dumps({k: round(v, 4) for k, v in adjusted_roi_means.items()}, indent=2)}

COMPUTED DIVERGENCE:
  Overload risk regions (>20% above baseline): {overload_risk_regions}
  Predicted preferred modality: {preferred_modality}

TASK:
Using zero-shot cross-population prediction from TRIBE v2, estimate how this \
learner's neural response will differ from the baseline population. Identify:
1. Which content elements will likely over-trigger cognitive overload for this profile.
2. Which modality (visual / audio / text) this learner's predicted brain patterns favour.
3. Generate a content adaptation plan — specific changes to pacing, visual density, \
narration style, and language complexity — tailored to this profile.

Return ONLY a JSON object with this schema:
{{
  "overload_triggers": [
    {{"element": "<content element>", "neural_basis": "<ROI + mechanism>"}}
  ],
  "preferred_modality": "visual" | "audio" | "text",
  "modality_justification": "<neural reasoning>",
  "adaptation_plan": {{
    "pacing": "<specific recommendation>",
    "visual_density": "<specific recommendation>",
    "narration_style": "<specific recommendation>",
    "language_complexity": "<specific recommendation>",
    "additional_accommodations": ["<item>", ...]
  }},
  "predicted_improvement": "<estimated effect on cognitive load scores>"
}}"""
        return self._call(user_msg)

    # ------------------------------------------------------------------
    # Prompt 5 — Reset stimulus suggestions
    # ------------------------------------------------------------------

    def suggest_reset_stimuli(
        self,
        modules: list[Any],
        reset_positions: list[int],
        fatigue_trajectory: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Prompt 5: Suggest two ACC-resetting interlude stimuli.

        Returns a list of 2 dicts with keys: title, type, duration_minutes, rationale.
        """
        module_list = [
            {"position": i, "title": m.title, "composite_load": round(m.composite_load, 1)}
            for i, m in enumerate(modules)
        ]
        user_msg = f"""You are optimizing a curriculum's content sequence using neural \
fatigue predictions from TRIBE v2.

COURSE MODULES (with composite cognitive load scores):
{json.dumps(module_list, indent=2)}

TRIBE v2 FATIGUE MODEL:
Cumulative activation of anterior cingulate cortex (ACC) across a 90-minute \
session degrades attention by approximately 12% per 20 minutes without a reset stimulus.

FATIGUE TRAJECTORY (without resets):
{json.dumps(fatigue_trajectory, indent=2)}

PLANNED RESET POSITIONS (module indices where resets will be inserted): {reset_positions}

TASK:
Recommend exactly 2 "reset stimuli" (e.g., a short story, a visual analogy, \
a humor break) that TRIBE v2 predicts will re-engage the ventral attention network.
Each reset should last 2–4 minutes and be appropriate for the surrounding content.

Return ONLY a JSON array with exactly 2 objects:
[
  {{
    "title": "<name of the reset stimulus>",
    "type": "story" | "visual_analogy" | "humor" | "reflection" | "physical",
    "duration_minutes": <float 2-4>,
    "rationale": "<which brain network is targeted and why>"
  }},
  {{
    "title": "...",
    "type": "...",
    "duration_minutes": ...,
    "rationale": "..."
  }}
]"""
        result = self._call(user_msg)
        # Unwrap if the LLM wrapped the array in an object
        if isinstance(result, dict):
            for key in ("stimuli", "reset_stimuli", "items", "data"):
                if key in result and isinstance(result[key], list):
                    return result[key]
            # Try first list value
            for v in result.values():
                if isinstance(v, list):
                    return v
            return [result]
        return result

    # ------------------------------------------------------------------
    # Internal LLM call routing
    # ------------------------------------------------------------------

    def _call(self, user_message: str) -> dict[str, Any]:
        """Dispatch to the configured backend and parse response as JSON."""
        if self._backend == "openai":
            raw = self._call_openai(user_message)
        elif self._backend == "anthropic":
            raw = self._call_anthropic(user_message)
        else:
            raise RuntimeError(
                f"Unknown LLM backend: '{self._backend}'. "
                "Set TRIBE_LLM_BACKEND to 'openai' or 'anthropic'."
            )
        return self._parse_json(raw)

    def _call_openai(self, user_message: str) -> str:
        from openai import OpenAI  # noqa: PLC0415

        client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        response = client.chat.completions.create(
            model=self._model,
            temperature=self._temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
        )
        return response.choices[0].message.content or "{}"

    def _call_anthropic(self, user_message: str) -> str:
        import anthropic  # noqa: PLC0415

        client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        msg = client.messages.create(
            model=self._model,
            max_tokens=2048,
            temperature=self._temperature,
            system=_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )
        return msg.content[0].text if msg.content else "{}"

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_backend() -> str:
        if os.environ.get("OPENAI_API_KEY"):
            return "openai"
        if os.environ.get("ANTHROPIC_API_KEY"):
            return "anthropic"
        raise EnvironmentError(
            "No LLM API key found. Set OPENAI_API_KEY or ANTHROPIC_API_KEY "
            "in your environment or .env file."
        )

    def _default_model(self) -> str:
        return "gpt-4o" if self._backend == "openai" else "claude-3-5-sonnet-20241022"

    @staticmethod
    def _parse_json(raw: str) -> dict[str, Any]:
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            # Strip markdown fences if present
            stripped = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            try:
                return json.loads(stripped)
            except json.JSONDecodeError as exc:
                return {"_parse_error": str(exc), "_raw_response": raw}
