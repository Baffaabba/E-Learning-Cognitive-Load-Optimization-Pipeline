"""
ELearningOptimizationPipeline — top-level orchestrator.

Composes all modules into four high-level operations matching the spec's
five prompts:

  analyze_variant(file_path, metadata)
    → Prompts 1 & 2: cognitive load report + design recommendations

  compare_variants(file_a, meta_a, file_b, meta_b, objective)
    → Prompt 3: A/B winner + hybrid suggestions

  personalize(file_path, learner_profile, metadata)
    → Prompt 4: learner-adapted content plan

  optimize_curriculum(modules)
    → Prompt 5: re-sequenced course with reset stimuli
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv

from tribe_2.inference import TribeInferenceEngine
from tribe_2.roi.atlas import ROIMapper
from tribe_2.scoring.cognitive_load import CognitiveLoadScorer
from tribe_2.scoring.ab_comparison import ABComparisonEngine
from tribe_2.scoring.personalization import LearnerProfileAdapter
from tribe_2.scoring.curriculum import CurriculumSequencer, CourseModule

load_dotenv()

_log = logging.getLogger(__name__)


class ELearningOptimizationPipeline:
    """End-to-end pipeline: raw content file → structured JSON report.

    Parameters
    ----------
    cache_folder : str | Path
        Directory for TRIBE v2 model checkpoint caching.
    hf_token : str | None
        HuggingFace token for LLaMA 3.2 access (or set HF_TOKEN env var).
    llm_backend : str | None
        ``"openai"`` | ``"anthropic"`` | None (auto-detect from env).
    llm_model : str | None
        Override the default LLM model name.
    use_llm : bool
        Set False to skip LLM calls (returns quantitative scores only).
    """

    def __init__(
        self,
        cache_folder: str | Path = "./cache",
        hf_token: str | None = None,
        llm_backend: str | None = None,
        llm_model: str | None = None,
        use_llm: bool = True,
    ) -> None:
        self._engine = TribeInferenceEngine(
            cache_folder=cache_folder,
            hf_token=hf_token or os.environ.get("HF_TOKEN"),
        )
        self._mapper = ROIMapper()
        self._scorer = CognitiveLoadScorer()
        self._comparator = ABComparisonEngine()
        self._adapter = LearnerProfileAdapter()
        self._sequencer = CurriculumSequencer()

        self._llm = None
        if use_llm:
            try:
                from tribe_2.llm import LLMAdvisor  # noqa: PLC0415
                self._llm = LLMAdvisor(backend=llm_backend, model=llm_model)
            except EnvironmentError:
                _log.warning("No LLM API key found — running in quantitative-only mode.")

    # ------------------------------------------------------------------
    # Prompt 1 & 2 — Analyze a single content variant
    # ------------------------------------------------------------------

    def analyze_variant(
        self,
        file_path: str | Path,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run full cognitive load analysis on one content file.

        Parameters
        ----------
        file_path : str | Path
            Path to a ``.mp4``, ``.wav``, ``.mp3``, or ``.txt`` file.
        metadata : dict, optional
            Content description (subject, format, visual style, audio,
            text density, learner profile). Passed to the LLM advisor.

        Returns
        -------
        dict with keys:
            file_path, metadata, roi_means, cognitive_load_scores,
            llm_analysis (Prompt 2 JSON, if LLM configured).
        """
        metadata = metadata or {}
        _log.info("analyze_variant: %s", file_path)
        preds, segments = self._engine.run(file_path)
        roi_means = self._mapper.get_mean_roi_activations(preds)
        load_scores = self._scorer.score(roi_means, content_meta=metadata)

        result: dict[str, Any] = {
            "file_path": str(file_path),
            "metadata": metadata,
            "activation_shape": list(preds.shape),
            "roi_means": {k: round(v, 4) for k, v in roi_means.items()},
            "cognitive_load_scores": {
                "intrinsic_load": load_scores["intrinsic_load"],
                "extraneous_load": load_scores["extraneous_load"],
                "germane_load": load_scores["germane_load"],
                "engagement": load_scores["engagement"],
            },
            "llm_analysis": None,
        }

        if self._llm is not None:
            result["llm_analysis"] = self._llm.analyze_variant(
                content_meta=metadata,
                roi_means=roi_means,
                load_scores=load_scores,
            )

        return result

    # ------------------------------------------------------------------
    # Prompt 3 — A/B comparison
    # ------------------------------------------------------------------

    def compare_variants(
        self,
        file_a: str | Path,
        meta_a: dict[str, Any],
        file_b: str | Path,
        meta_b: dict[str, Any],
        objective: str = "",
        preds_a: np.ndarray | None = None,
        preds_b: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Compare two content variants and declare a neural winner.

        Parameters
        ----------
        preds_a, preds_b : np.ndarray, optional
            Pre-computed TRIBE v2 predictions. If supplied, inference for that
            variant is skipped (avoids redundant computation when the caller
            already ran ``analyze_variant``).

        Returns
        -------
        dict with keys:
            variant_a, variant_b (each with roi_means + load scores),
            quantitative_comparison (from ABComparisonEngine),
            llm_comparison (Prompt 3 JSON, if LLM configured).
        """
        _log.info("compare_variants: %s vs %s", file_a, file_b)
        if preds_a is None:
            preds_a, _ = self._engine.run(file_a)
        if preds_b is None:
            preds_b, _ = self._engine.run(file_b)

        roi_a = self._mapper.get_mean_roi_activations(preds_a)
        roi_b = self._mapper.get_mean_roi_activations(preds_b)

        scores_a = self._scorer.score(roi_a, content_meta=meta_a)
        scores_b = self._scorer.score(roi_b, content_meta=meta_b)

        quant = self._comparator.compare(
            roi_a=roi_a, roi_b=roi_b,
            objective=objective,
            meta_a=meta_a, meta_b=meta_b,
        )

        result: dict[str, Any] = {
            "objective": objective,
            "variant_a": {
                "file_path": str(file_a),
                "metadata": meta_a,
                "roi_means": {k: round(v, 4) for k, v in roi_a.items()},
                "cognitive_load_scores": {
                    k: scores_a[k] for k in
                    ("intrinsic_load", "extraneous_load", "germane_load", "engagement")
                },
            },
            "variant_b": {
                "file_path": str(file_b),
                "metadata": meta_b,
                "roi_means": {k: round(v, 4) for k, v in roi_b.items()},
                "cognitive_load_scores": {
                    k: scores_b[k] for k in
                    ("intrinsic_load", "extraneous_load", "germane_load", "engagement")
                },
            },
            "quantitative_comparison": quant,
            "llm_comparison": None,
        }

        if self._llm is not None:
            result["llm_comparison"] = self._llm.compare_variants(
                variant_a={"meta": meta_a, "roi_means": roi_a},
                variant_b={"meta": meta_b, "roi_means": roi_b},
                comparison_result=quant,
                objective=objective,
            )

        return result

    # ------------------------------------------------------------------
    # Prompt 4 — Learner profile personalization
    # ------------------------------------------------------------------

    def personalize(
        self,
        file_path: str | Path,
        learner_profile: dict[str, str],
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Adapt a content file's design for a specific learner profile.

        Parameters
        ----------
        file_path : str | Path
            Baseline content file.
        learner_profile : dict
            Keys: age_group, primary_language, cognitive_trait,
            prior_knowledge_level (all optional strings).
        metadata : dict, optional
            Content description.

        Returns
        -------
        dict with keys:
            baseline_analysis, learner_profile, adaptation_report.
        """
        metadata = metadata or {}
        preds, _ = self._engine.run(file_path)
        baseline_roi_means = self._mapper.get_mean_roi_activations(preds)

        adaptation = self._adapter.adapt(
            baseline_roi_means=baseline_roi_means,
            learner_profile=learner_profile,
            baseline_content_meta=metadata,
            llm_advisor=self._llm,
        )

        baseline_scores = self._scorer.score(baseline_roi_means, content_meta=metadata)

        return {
            "file_path": str(file_path),
            "learner_profile": learner_profile,
            "baseline_cognitive_load": {
                k: baseline_scores[k] for k in
                ("intrinsic_load", "extraneous_load", "germane_load", "engagement")
            },
            "adaptation_report": adaptation,
        }

    # ------------------------------------------------------------------
    # Prompt 5 — Curriculum sequencing
    # ------------------------------------------------------------------

    def optimize_curriculum(
        self,
        modules: list[CourseModule],
    ) -> dict[str, Any]:
        """Re-sequence a course to distribute cognitive load and minimise fatigue.

        Parameters
        ----------
        modules : list[CourseModule]
            Each module should have pre-scored cognitive load values
            (from ``analyze_variant``) set on its fields.

        Returns
        -------
        Full dict from ``CurriculumSequencer.resequence()``, augmented
        with LLM-generated reset stimuli if an LLM is configured.
        """
        analysis = self._sequencer.analyze_sequence(modules)
        optimized = self._sequencer.resequence(modules, llm_advisor=self._llm)
        return {
            "current_sequence_analysis": analysis,
            **optimized,
        }

    # ------------------------------------------------------------------
    # Convenience: run all prompts on one file
    # ------------------------------------------------------------------

    def full_report(
        self,
        file_path: str | Path,
        metadata: dict[str, Any] | None = None,
        learner_profile: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Run Prompts 1, 2, and 4 (if learner_profile provided) on one file."""
        variant = self.analyze_variant(file_path, metadata)
        report: dict[str, Any] = {"variant_analysis": variant}
        if learner_profile:
            report["personalization"] = self.personalize(
                file_path, learner_profile, metadata
            )
        return report
