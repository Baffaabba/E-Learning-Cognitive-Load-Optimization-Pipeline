"""
ABComparisonEngine — compares two content variants using their TRIBE v2
ROI activation profiles to determine which will produce superior learning
outcomes (Prompt 3 from the spec).

Comparison dimensions (from spec):
  1. Attentional networks — DAN vs DMN (higher DMN = mind-wandering)
  2. Working memory — dlPFC activation (higher = better encoding)
  3. Bilateral auditory balance — left vs right STG symmetry (cleaner audio)
  4. Winner declaration with confidence score (0–100%)
  5. Hybrid design suggestion (delegated to LLMAdvisor)
"""

from __future__ import annotations

from typing import Any

import numpy as np

from tribe_2.config import DEFAULT_CONFIG
from tribe_2.scoring.utils import to_means


class ABComparisonEngine:
    """Compare two content variants on neural engagement metrics.

    Parameters
    ----------
    eps : float
        Small constant to avoid division by zero.
    """

    def __init__(self, eps: float = 1e-6) -> None:
        self._eps = eps

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compare(
        self,
        roi_a: dict[str, Any],
        roi_b: dict[str, Any],
        objective: str = "",
        meta_a: dict[str, Any] | None = None,
        meta_b: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compare variant A vs variant B on all four neural dimensions.

        Parameters
        ----------
        roi_a, roi_b : dict
            ROI activation dicts from ``ROIMapper.get_roi_activations()``
            or ``get_mean_roi_activations()``. Both scalar and array values
            are accepted (arrays are collapsed to their mean).
        objective : str
            The target learning outcome (e.g. "Learner can write a for-loop
            from memory after one viewing").
        meta_a, meta_b : dict, optional
            Content metadata for each variant.

        Returns
        -------
        dict with structure matching the Prompt 3 JSON spec:
            attention_analysis    : dict
            working_memory        : dict
            auditory_balance      : dict
            winner                : "A" | "B" | "tie"
            confidence            : int 0–100
            neural_reasoning      : str
            dimension_scores      : dict (raw dimension-level comparison)
            meta_a, meta_b        : echoed metadata
        """
        means_a = to_means(roi_a)
        means_b = to_means(roi_b)

        attn = self._attention_analysis(means_a, means_b)
        wm = self._working_memory_analysis(means_a, means_b)
        audio = self._auditory_balance_analysis(means_a, means_b)

        # Aggregate per dimension: positive = variant A is better
        # Score each dimension on a -1 (B wins) to +1 (A wins) scale
        dim_scores = {
            "attention_dan_dmn": attn["advantage"],
            "working_memory_dlpfc": wm["advantage"],
            "auditory_balance": audio["advantage"],
        }

        # Weighted final score → winner + confidence
        weights = {
            "attention_dan_dmn": DEFAULT_CONFIG.AB_ATTENTION_W,
            "working_memory_dlpfc": DEFAULT_CONFIG.AB_WORKING_MEMORY_W,
            "auditory_balance": DEFAULT_CONFIG.AB_AUDITORY_W,
        }
        weighted = sum(dim_scores[k] * weights[k] for k in dim_scores)

        # Map weighted advantage to winner and confidence
        if abs(weighted) < DEFAULT_CONFIG.ADVANTAGE_THRESHOLD:
            winner = "tie"
            confidence = 50
        else:
            winner = "A" if weighted > 0 else "B"
            confidence = int(round(min(abs(weighted) * 100 * 1.2, 100)))

        reasoning = self._build_reasoning(attn, wm, audio, winner, objective)

        return {
            "variant_a_meta": meta_a or {},
            "variant_b_meta": meta_b or {},
            "learning_objective": objective,
            "attention_analysis": attn,
            "working_memory": wm,
            "auditory_balance": audio,
            "dimension_scores": dim_scores,
            "winner": winner,
            "confidence": confidence,
            "neural_reasoning": reasoning,
        }

    # ------------------------------------------------------------------
    # Dimension analyses
    # ------------------------------------------------------------------

    def _attention_analysis(
        self, a: dict, b: dict
    ) -> dict[str, Any]:
        """Compare DAN/DMN ratios. Higher DAN proportion = better engagement."""
        dan_a = max(a.get("dan", 0.0), 0.0)
        dmn_a = max(a.get("dmn", 0.0), 0.0)
        dan_b = max(b.get("dan", 0.0), 0.0)
        dmn_b = max(b.get("dmn", 0.0), 0.0)

        ratio_a = dan_a / (dan_a + dmn_a + self._eps)
        ratio_b = dan_b / (dan_b + dmn_b + self._eps)

        advantage = float(ratio_a - ratio_b)  # positive = A wins
        interpretation = (
            "Variant A keeps learners more focused "
            f"(DAN proportion: {ratio_a:.2%} vs {ratio_b:.2%})"
            if advantage > 0.02
            else "Variant B keeps learners more focused "
            f"(DAN proportion: {ratio_b:.2%} vs {ratio_a:.2%})"
            if advantage < -0.02
            else "Both variants produce similar attentional engagement "
            f"(DAN proportions: A={ratio_a:.2%}, B={ratio_b:.2%})"
        )

        return {
            "variant_a_dan_proportion": round(ratio_a, 4),
            "variant_b_dan_proportion": round(ratio_b, 4),
            "variant_a_dmn_proportion": round(1 - ratio_a, 4),
            "variant_b_dmn_proportion": round(1 - ratio_b, 4),
            "mind_wandering_alert_a": dmn_a > dan_a,
            "mind_wandering_alert_b": dmn_b > dan_b,
            "advantage": advantage,
            "interpretation": interpretation,
        }

    def _working_memory_analysis(
        self, a: dict, b: dict
    ) -> dict[str, Any]:
        """Compare dlPFC activation as a proxy for working memory engagement."""
        dlpfc_a = a.get("dlpfc", 0.0)
        dlpfc_b = b.get("dlpfc", 0.0)
        broca_a = a.get("broca", 0.0)
        broca_b = b.get("broca", 0.0)

        # Combined executive load: dlPFC dominates
        exec_a = DEFAULT_CONFIG.AB_EXEC_DLPFC_W * dlpfc_a + DEFAULT_CONFIG.AB_EXEC_BROCA_W * broca_a
        exec_b = DEFAULT_CONFIG.AB_EXEC_DLPFC_W * dlpfc_b + DEFAULT_CONFIG.AB_EXEC_BROCA_W * broca_b

        # Normalise to -1..+1 advantage
        total = abs(exec_a) + abs(exec_b) + self._eps
        advantage = float((exec_a - exec_b) / total)

        return {
            "variant_a_dlpfc": round(float(dlpfc_a), 4),
            "variant_b_dlpfc": round(float(dlpfc_b), 4),
            "variant_a_combined_executive": round(float(exec_a), 4),
            "variant_b_combined_executive": round(float(exec_b), 4),
            "advantage": advantage,
            "higher_working_memory_engagement": "A" if exec_a >= exec_b else "B",
            "interpretation": (
                f"Variant {'A' if exec_a >= exec_b else 'B'} drives stronger "
                "working memory engagement via dlPFC/Broca activation, "
                "indicating the material is being actively processed rather "
                "than passively received."
            ),
        }

    def _auditory_balance_analysis(
        self, a: dict, b: dict
    ) -> dict[str, Any]:
        """Compare bilateral STG activation symmetry (cleaner audio processing)."""
        la = a.get("auditory_cortex_left", 0.0)
        ra = a.get("auditory_cortex_right", 0.0)
        lb = b.get("auditory_cortex_left", 0.0)
        rb = b.get("auditory_cortex_right", 0.0)

        # Symmetry index: 0 = perfectly balanced, 1 = fully lateralised
        sym_a = 1.0 - abs(la - ra) / (la + ra + self._eps)
        sym_b = 1.0 - abs(lb - rb) / (lb + rb + self._eps)

        # Also consider absolute strength (louder/cleaner audio → higher STG)
        strength_a = (la + ra) / 2
        strength_b = (lb + rb) / 2

        # Combined: symmetry weighted by AB_AUDIO_SYMMETRY_W, strength by AB_AUDIO_STRENGTH_W
        combined_a = (DEFAULT_CONFIG.AB_AUDIO_SYMMETRY_W * sym_a
                      + DEFAULT_CONFIG.AB_AUDIO_STRENGTH_W * strength_a / (strength_a + strength_b + self._eps))
        combined_b = (DEFAULT_CONFIG.AB_AUDIO_SYMMETRY_W * sym_b
                      + DEFAULT_CONFIG.AB_AUDIO_STRENGTH_W * strength_b / (strength_a + strength_b + self._eps))
        advantage = float(combined_a - combined_b)

        return {
            "variant_a": {"left_stg": round(float(la), 4), "right_stg": round(float(ra), 4),
                          "symmetry_index": round(float(sym_a), 4)},
            "variant_b": {"left_stg": round(float(lb), 4), "right_stg": round(float(rb), 4),
                          "symmetry_index": round(float(sym_b), 4)},
            "advantage": advantage,
            "better_audio_processing": "A" if advantage >= 0 else "B",
            "interpretation": (
                f"Variant {'A' if advantage >= 0 else 'B'} produces more balanced "
                "bilateral auditory cortex activation "
                f"(symmetry: A={sym_a:.2%}, B={sym_b:.2%}), "
                "suggesting cleaner auditory signal processing."
            ),
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_reasoning(
        self,
        attn: dict,
        wm: dict,
        audio: dict,
        winner: str,
        objective: str,
    ) -> str:
        lines = [
            f"Winner: Variant {winner}",
            "",
            "Attentional Networks:",
            f"  {attn['interpretation']}",
            "",
            "Working Memory (dlPFC):",
            f"  {wm['interpretation']}",
            "",
            "Auditory Processing:",
            f"  {audio['interpretation']}",
        ]
        if objective:
            lines.extend([
                "",
                f"Learning Objective: {objective}",
                (
                    f"Variant {winner} is predicted to better support achievement "
                    "of this objective based on combined neural engagement metrics."
                    if winner != "tie"
                    else
                    "Both variants show equivalent predicted neural support for "
                    "this learning objective. Consider other factors (prior "
                    "knowledge, learner preference) to differentiate."
                ),
            ])
        return "\n".join(lines)


