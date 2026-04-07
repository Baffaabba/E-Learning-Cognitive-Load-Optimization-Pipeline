"""
LearnerProfileAdapter — Prompt 4 implementation.

TRIBE v2 does not have a learner-conditioned inference mode. This module
bridges that gap by combining:

  1. Quantitative divergence estimation — heuristic adjustments to baseline
     ROI activation patterns based on known neuroscience of the learner
     profile (age, language background, cognitive traits, prior knowledge).

  2. LLM-generated adaptation plan — the adjusted activations are forwarded
     to LLMAdvisor which applies the Prompt 4 system prompt to produce a
     structured content adaptation plan.

All numeric deltas are expressed as multiplicative factors applied to the
baseline mean ROI activations.
"""

from __future__ import annotations

from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Profile adjustment heuristics
# ---------------------------------------------------------------------------
# Each entry in the table maps a (trait_key, trait_value_substring) pattern
# to a dict of ROI multiplicative deltas (1.0 = no change).
# Sourced from the cognitive neuroscience literature.
_PROFILE_ADJUSTMENTS: list[tuple[str, str, dict[str, float]]] = [
    # Age group: older adults show increased DMN, reduced DAN efficiency
    ("age_group", "55", {"dmn": 1.18, "dan": 0.85, "dlpfc": 0.90}),
    ("age_group", "60", {"dmn": 1.20, "dan": 0.83, "dlpfc": 0.88}),
    ("age_group", "65", {"dmn": 1.22, "dan": 0.80, "dlpfc": 0.85}),
    ("age_group", "70", {"dmn": 1.25, "dan": 0.78, "dlpfc": 0.82}),
    # Second language learners: increased Broca/IFG load for language processing
    ("primary_language", "second language",
     {"broca": 1.25, "dlpfc": 1.10, "auditory_cortex_left": 1.12}),
    # ADHD: hyperactive DMN, under-recruited DAN; ACC overloaded
    ("cognitive_trait", "adhd",
     {"dmn": 1.30, "dan": 0.75, "acc": 1.20, "dlpfc": 0.85}),
    ("cognitive_trait", "attention deficit",
     {"dmn": 1.30, "dan": 0.75, "acc": 1.20, "dlpfc": 0.85}),
    # High visual processing preference: stronger visual cortex engagement
    ("cognitive_trait", "visual",
     {"visual_cortex": 1.20, "dan": 1.05}),
    # Prior knowledge: novices rely more on working memory;
    # intermediates show more efficient hippocampal encoding
    ("prior_knowledge_level", "novice",
     {"dlpfc": 1.20, "parahippocampal": 0.85}),
    ("prior_knowledge_level", "beginner",
     {"dlpfc": 1.15, "parahippocampal": 0.88}),
    ("prior_knowledge_level", "intermediate",
     {"dlpfc": 0.95, "parahippocampal": 1.10}),
    ("prior_knowledge_level", "advanced",
     {"dlpfc": 0.85, "parahippocampal": 1.20}),
]


class LearnerProfileAdapter:
    """Adapt baseline TRIBE v2 predictions to a specific learner profile.

    The adapter applies heuristic ROI adjustments derived from the
    neuroscience literature, then passes the adjusted activation summary
    to the LLM advisor to produce a structured content adaptation plan.
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def adapt(
        self,
        baseline_roi_means: dict[str, float],
        learner_profile: dict[str, str],
        baseline_content_meta: dict[str, Any] | None = None,
        llm_advisor=None,
    ) -> dict[str, Any]:
        """Estimate profile-adjusted activations and generate adaptation plan.

        Parameters
        ----------
        baseline_roi_means : dict
            Time-averaged ROI activations from
            ``ROIMapper.get_mean_roi_activations(preds)`` for the
            baseline (average-population) content version.
        learner_profile : dict
            Keys expected (all optional):
              age_group, primary_language, cognitive_trait,
              prior_knowledge_level.
        baseline_content_meta : dict, optional
            Metadata describing the baseline content variant.
        llm_advisor : LLMAdvisor, optional
            If provided, generates the qualitative adaptation plan.
            If None, only the quantitative divergence is returned.

        Returns
        -------
        dict matching the Prompt 4 JSON output schema:
            learner_profile       : dict (echoed)
            baseline_roi_means    : dict
            adjusted_roi_means    : dict
            roi_divergence        : dict (delta factors per ROI)
            overload_risk_regions : list[str]
            preferred_modality    : str
            adaptation_plan       : dict (from LLM, or placeholder)
        """
        adjusted = self._apply_adjustments(baseline_roi_means, learner_profile)
        divergence = {
            roi: round(adjusted.get(roi, baseline_roi_means.get(roi, 0))
                       / (baseline_roi_means.get(roi, 1e-6)), 3)
            for roi in set(baseline_roi_means) | set(adjusted)
        }

        overload_risk = self._detect_overload_risk(adjusted, baseline_roi_means)
        preferred_modality = self._infer_preferred_modality(adjusted, learner_profile)

        result: dict[str, Any] = {
            "learner_profile": learner_profile,
            "baseline_content_meta": baseline_content_meta or {},
            "baseline_roi_means": {k: round(v, 4) for k, v in baseline_roi_means.items()},
            "adjusted_roi_means": {k: round(float(v), 4) for k, v in adjusted.items()},
            "roi_divergence_factors": divergence,
            "overload_risk_regions": overload_risk,
            "preferred_modality": preferred_modality,
            "adaptation_plan": None,
        }

        if llm_advisor is not None:
            result["adaptation_plan"] = llm_advisor.adapt_for_learner(
                baseline_roi_means=baseline_roi_means,
                adjusted_roi_means=adjusted,
                learner_profile=learner_profile,
                overload_risk_regions=overload_risk,
                preferred_modality=preferred_modality,
                baseline_content_meta=baseline_content_meta,
            )
        else:
            result["adaptation_plan"] = self._placeholder_plan(
                overload_risk, preferred_modality, learner_profile
            )

        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _apply_adjustments(
        self,
        baseline: dict[str, float],
        profile: dict[str, str],
    ) -> dict[str, float]:
        """Apply all matching heuristic adjustments to baseline ROI means."""
        adjusted = dict(baseline)
        for trait_key, trait_substr, roi_deltas in _PROFILE_ADJUSTMENTS:
            trait_value = profile.get(trait_key, "").lower()
            if trait_substr.lower() in trait_value:
                for roi, factor in roi_deltas.items():
                    if roi in adjusted:
                        adjusted[roi] = adjusted[roi] * factor
        return adjusted

    def _detect_overload_risk(
        self,
        adjusted: dict[str, float],
        baseline: dict[str, float],
    ) -> list[str]:
        """Flag ROIs where adjusted activation exceeds baseline by >20%."""
        at_risk: list[str] = []
        for roi in adjusted:
            base = baseline.get(roi, 0.0)
            if base > 0 and adjusted[roi] > base * 1.20:
                at_risk.append(roi)
        return sorted(at_risk)

    def _infer_preferred_modality(
        self,
        adjusted: dict[str, float],
        profile: dict[str, str],
    ) -> str:
        """Heuristically determine which sensory modality this profile favours."""
        trait = profile.get("cognitive_trait", "").lower()
        if "visual" in trait:
            return "visual"
        if "auditory" in trait or "audio" in trait:
            return "audio"

        visual_signal = adjusted.get("visual_cortex", 0.0)
        audio_signal = (
            adjusted.get("auditory_cortex_left", 0.0)
            + adjusted.get("auditory_cortex_right", 0.0)
        ) / 2
        text_signal = adjusted.get("broca", 0.0)

        scores = {"visual": visual_signal, "audio": audio_signal, "text": text_signal}
        return max(scores, key=lambda k: scores[k])

    @staticmethod
    def _placeholder_plan(
        overload_risk: list[str], preferred_modality: str, profile: dict
    ) -> dict[str, Any]:
        """Fallback adaptation plan when no LLM advisor is available."""
        return {
            "note": "LLMAdvisor not configured. Provide OPENAI_API_KEY or ANTHROPIC_API_KEY for full qualitative recommendations.",
            "quantitative_summary": {
                "overload_risk_regions": overload_risk,
                "preferred_modality": preferred_modality,
            },
            "basic_recommendations": [
                f"Increase proportion of {preferred_modality} elements for this learner profile.",
                "Reduce on-screen text density if dlPFC or Broca show elevated activation.",
                "Add more frequent pause/reflection moments if ACC shows overload risk.",
            ],
        }
