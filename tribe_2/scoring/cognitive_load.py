"""
CognitiveLoadScorer — maps ROI activation signals to the three cognitive load
dimensions defined by Sweller's Cognitive Load Theory:

  Intrinsic Load  — complexity inherent to the material
  Extraneous Load — noise introduced by poor design choices
  Germane Load    — productive effort leading to schema formation

All scores are returned on a 0–100 scale.

Neural mapping rationale
------------------------
Intrinsic   ← dlPFC (working memory) + Broca's area (linguistic complexity)
Extraneous  ← rSTS + Precuneus (sensory noise) + DMN/DAN ratio (mind-wandering)
Germane     ← Parahippocampal gyrus (schema encoding) modulated by DAN
Engagement  ← DAN / (DAN + DMN) ratio
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from tribe_2.config import DEFAULT_CONFIG
from tribe_2.scoring.utils import to_means


class CognitiveLoadScorer:
    """Convert ROI activation dicts to Intrinsic/Extraneous/Germane scores.

    Parameters
    ----------
    eps : float
        Small constant to avoid division by zero in ratio computations.
    """

    def __init__(self, eps: float = 1e-6) -> None:
        self._eps = eps

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def score(
        self,
        roi_activations: Mapping[str, np.ndarray | float],
        content_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compute cognitive load scores from ROI activation signals.

        Parameters
        ----------
        roi_activations : dict
            Values may be per-timestep arrays or scalar floats.
            As produced by ``ROIMapper.get_roi_activations()`` or
            ``ROIMapper.get_mean_roi_activations()``.
        content_meta : dict, optional
            Metadata about the content variant (subject, format, etc.).
            Passed through unchanged into the returned report.

        Returns
        -------
        dict with keys:
            intrinsic_load    : int 0–100
            extraneous_load   : int 0–100
            germane_load      : int 0–100
            engagement        : int 0–100
            roi_means         : dict[roi → float]
            supporting_data   : dict (raw intermediate values)
            content_meta      : dict (echoed back)
        """
        means = to_means(roi_activations)
        intrinsic = self._intrinsic_score(means)
        extraneous = self._extraneous_score(means)
        germane = self._germane_score(means)
        engagement = self._engagement_score(means)

        return {
            "intrinsic_load": intrinsic,
            "extraneous_load": extraneous,
            "germane_load": germane,
            "engagement": engagement,
            "roi_means": means,
            "supporting_data": {
                "intrinsic_components": {
                    "dlpfc": round(float(means.get("dlpfc", 0)), 4),
                    "broca": round(float(means.get("broca", 0)), 4),
                },
                "extraneous_components": {
                    "rsts": round(float(means.get("rsts", 0)), 4),
                    "precuneus": round(float(means.get("precuneus", 0)), 4),
                    "dmn_dan_ratio": round(
                        self._dmn_dan_ratio(means), 4
                    ),
                },
                "germane_components": {
                    "parahippocampal": round(float(means.get("parahippocampal", 0)), 4),
                    "dan": round(float(means.get("dan", 0)), 4),
                },
                "engagement_components": {
                    "dan": round(float(means.get("dan", 0)), 4),
                    "dmn": round(float(means.get("dmn", 0)), 4),
                },
            },
            "content_meta": content_meta or {},
        }

    def score_timeseries(
        self,
        roi_activations: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        """Compute per-timestep scores (useful for temporal load analysis).

        Returns
        -------
        dict with keys: intrinsic_load, extraneous_load, germane_load,
        engagement — each an np.ndarray of shape (n_timesteps,).
        """
        # Convert each activation to a per-timestep scalar by ensuring arrays
        n_timesteps = next(
            (len(v) for v in roi_activations.values() if hasattr(v, "__len__")),
            1,
        )
        results: dict[str, list] = {
            k: [] for k in ("intrinsic_load", "extraneous_load", "germane_load", "engagement")
        }
        for t in range(n_timesteps):
            step = {
                roi: (arr[t] if hasattr(arr, "__getitem__") else arr)
                for roi, arr in roi_activations.items()
            }
            s = self.score(step)
            for k in results:
                results[k].append(s[k])
        return {k: np.array(v) for k, v in results.items()}

    # ------------------------------------------------------------------
    # Scoring formulae
    # ------------------------------------------------------------------

    def _intrinsic_score(self, means: dict[str, float]) -> int:
        """dlPFC + Broca's area → working memory + language load."""
        dlpfc = means.get("dlpfc", 0.0)
        broca = means.get("broca", 0.0)
        raw = DEFAULT_CONFIG.INTRINSIC_DLPFC_W * dlpfc + DEFAULT_CONFIG.INTRINSIC_BROCA_W * broca
        return self._normalize(raw, baseline=0.0, scale=DEFAULT_CONFIG.NORMALIZATION_SCALE)

    def _extraneous_score(self, means: dict[str, float]) -> int:
        """rSTS + Precuneus (sensory noise) + DMN/DAN imbalance."""
        rsts = means.get("rsts", 0.0)
        precuneus = means.get("precuneus", 0.0)
        dmn_ratio = self._dmn_dan_ratio(means)
        raw = (DEFAULT_CONFIG.EXTRANEOUS_RSTS_W * rsts
               + DEFAULT_CONFIG.EXTRANEOUS_PRECUNEUS_W * precuneus
               + DEFAULT_CONFIG.EXTRANEOUS_DMNDAN_W * dmn_ratio)
        return self._normalize(raw, baseline=0.0, scale=DEFAULT_CONFIG.NORMALIZATION_SCALE)

    def _germane_score(self, means: dict[str, float]) -> int:
        """Parahippocampal gyrus (schema formation) weighted by DAN."""
        para = means.get("parahippocampal", 0.0)
        dan = means.get("dan", 0.0)
        raw = DEFAULT_CONFIG.GERMANE_PARA_W * para + DEFAULT_CONFIG.GERMANE_DAN_W * dan
        return self._normalize(raw, baseline=0.0, scale=DEFAULT_CONFIG.NORMALIZATION_SCALE)

    def _engagement_score(self, means: dict[str, float]) -> int:
        """DAN / (DAN + DMN) — 100 = fully attentive, 0 = mind-wandering."""
        dan = max(means.get("dan", 0.0), 0.0)
        dmn = max(means.get("dmn", 0.0), 0.0)
        ratio = dan / (dan + dmn + self._eps)
        return int(round(ratio * 100))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _dmn_dan_ratio(self, means: dict[str, float]) -> float:
        """Return DMN / (DMN + DAN), range 0–1. Higher → more mind-wandering."""
        dmn = max(means.get("dmn", 0.0), 0.0)
        dan = max(means.get("dan", 0.0), 0.0)
        return dmn / (dmn + dan + self._eps)

    def _normalize(self, raw: float, baseline: float, scale: float) -> int:
        """Map a raw activation value to a 0–100 integer score.

        Linear rescaling: assumes typical TRIBE v2 activation magnitudes
        fall in the range [baseline, baseline + scale]. Values outside this
        range are clamped.
        """
        normalized = (raw - baseline) / (scale + self._eps)
        return int(round(np.clip(normalized * 100, 0, 100)))


