"""
ROIMapper — maps predicted fsaverage5 cortical activations to named brain regions.

Uses the Schaefer 2018 400-parcel 7-network atlas loaded via nilearn.
At first call, the parcellation labels are fetched/cached and vertex
index arrays are built for each ROI defined in regions.json.
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

_log = logging.getLogger(__name__)
_REGIONS_JSON = Path(__file__).parent / "regions.json"

# Frozenset of valid ROI names loaded once at import time.
with open(_REGIONS_JSON) as _f:
    _ROI_CFG = json.load(_f)
ROI_NAMES: frozenset[str] = frozenset(_ROI_CFG["rois"].keys())


class ROIMapper:
    """Maps (n_timesteps, n_vertices) activation arrays to named ROI signals.

    Parameters
    ----------
    regions_config:
        Path to regions.json. Defaults to the bundled file.
    """

    def __init__(self, regions_config: str | Path = _REGIONS_JSON) -> None:
        with open(regions_config) as f:
            self._cfg: dict[str, Any] = json.load(f)

        self._roi_defs: dict[str, dict] = self._cfg["rois"]
        self._atlas_cfg: dict = self._cfg["atlas"]
        self._vertex_indices: dict[str, np.ndarray] | None = None  # built lazily

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_roi_activations(
        self, preds: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Extract mean activation per timestep for each named ROI.

        Parameters
        ----------
        preds : np.ndarray, shape (n_timesteps, n_vertices)
            Output from TribeInferenceEngine.run().

        Returns
        -------
        dict mapping roi_name → np.ndarray of shape (n_timesteps,)
        """
        if self._vertex_indices is None:
            self._build_vertex_indices(n_vertices=preds.shape[1])

        result: dict[str, np.ndarray] = {}
        for roi_name, idx in self._vertex_indices.items():
            if len(idx) == 0:
                result[roi_name] = np.zeros(preds.shape[0])
            else:
                result[roi_name] = preds[:, idx].mean(axis=1)
        return result

    def get_mean_roi_activations(
        self, preds: np.ndarray
    ) -> dict[str, float]:
        """Return the time-averaged mean activation for each ROI (scalar)."""
        per_timestep = self.get_roi_activations(preds)
        return {roi: float(arr.mean()) for roi, arr in per_timestep.items()}

    @property
    def roi_names(self) -> list[str]:
        return list(self._roi_defs.keys())

    @property
    def config(self) -> dict[str, Any]:
        return self._cfg

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_vertex_indices(self, n_vertices: int) -> None:
        """Fetch the Schaefer atlas via nilearn and resolve vertex indices."""
        try:
            vertex_labels, label_names = _fetch_schaefer_labels_cached(
                n_rois=self._atlas_cfg["n_rois"],
                yeo_networks=self._atlas_cfg["yeo_networks"],
                n_per_hemi=self._atlas_cfg["n_vertices_per_hemisphere"],
            )
        except RuntimeError as exc:
            _log.warning(
                "Schaefer atlas unavailable (%s). "
                "Falling back to uniform random ROI assignment.",
                exc,
            )
            vertex_labels, label_names = None, None
        except OSError as exc:
            _log.warning(
                "I/O error loading Schaefer atlas (%s). "
                "Falling back to uniform random ROI assignment.",
                exc,
            )
            vertex_labels, label_names = None, None

        if vertex_labels is not None:
            assert label_names is not None  # set together with vertex_labels
            _log.info("Schaefer atlas loaded — building vertex indices.")
            self._vertex_indices = self._resolve_from_labels(vertex_labels, label_names, n_vertices)
        else:
            self._vertex_indices = self._fallback_random_indices(n_vertices)

    def _resolve_from_labels(
        self, vertex_labels: np.ndarray, label_names: list[str], n_vertices: int
    ) -> dict[str, np.ndarray]:
        """Map ROI definitions to vertex index arrays using label name matching."""
        n_per_hemi = self._atlas_cfg["n_vertices_per_hemisphere"]
        indices: dict[str, np.ndarray] = {}

        for roi_name, roi_def in self._roi_defs.items():
            network_prefixes: list[str] = roi_def.get("schaefer_network_prefixes", [])
            label_contains: list[str] = roi_def.get("schaefer_label_contains", [])
            hemispheres: list[str] = roi_def.get("hemispheres", ["LH", "RH"])

            matched_parcel_indices: list[int] = []
            for parcel_idx, parcel_name in enumerate(label_names, start=1):
                if not any(
                    f"_{hemi}_" in parcel_name for hemi in hemispheres
                ):
                    continue
                network_match = any(
                    f"_{net}_" in parcel_name or f"_{net}" in parcel_name
                    for net in network_prefixes
                )
                if not network_match:
                    continue
                if label_contains:
                    sub_match = any(sub in parcel_name for sub in label_contains)
                    if not sub_match:
                        continue
                matched_parcel_indices.append(parcel_idx)

            # Fall back to entire network if no sub-label matches
            if not matched_parcel_indices and not label_contains:
                for parcel_idx, parcel_name in enumerate(label_names, start=1):
                    if not any(
                        f"_{hemi}_" in parcel_name for hemi in hemispheres
                    ):
                        continue
                    if any(
                        f"_{net}_" in parcel_name or f"_{net}" in parcel_name
                        for net in network_prefixes
                    ):
                        matched_parcel_indices.append(parcel_idx)

            vertex_mask = np.isin(
                vertex_labels[: n_per_hemi * 2], matched_parcel_indices
            )
            indices[roi_name] = np.where(vertex_mask)[0]

        return indices

    def _fallback_random_indices(self, n_vertices: int) -> dict[str, np.ndarray]:
        """Deterministic pseudo-random vertex assignment (no atlas available)."""
        rng = np.random.default_rng(seed=42)
        n_per_hemi = self._atlas_cfg["n_vertices_per_hemisphere"]
        lh = np.arange(n_per_hemi)
        rh = np.arange(n_per_hemi, min(n_per_hemi * 2, n_vertices))

        roi_sizes = {
            "visual_cortex": 2000, "auditory_cortex_left": 500,
            "auditory_cortex_right": 500, "dlpfc": 600, "acc": 300,
            "rsts": 400, "precuneus": 500, "dmn": 3000, "dan": 2000,
            "parahippocampal": 400, "broca": 300,
        }
        indices: dict[str, np.ndarray] = {}
        for roi_name in self._roi_defs:
            size = roi_sizes.get(roi_name, 300)
            hemi_def = self._roi_defs[roi_name].get("hemispheres", ["LH", "RH"])
            pool = np.concatenate(
                ([lh] if "LH" in hemi_def else [])
                + ([rh] if "RH" in hemi_def else [])
            )
            chosen = rng.choice(pool, size=min(size, len(pool)), replace=False)
            indices[roi_name] = np.sort(chosen)
        return indices


# ---------------------------------------------------------------------------
# Module-level cached atlas fetch — shared across all ROIMapper instances.
# ---------------------------------------------------------------------------

# lru_cache stores the result by (n_rois, yeo_networks, n_per_hemi) so that
# different config values each get their own cache entry, while repeated calls
# with the same config share the result (avoids repeated nilearn downloads).
@lru_cache(maxsize=4)
def _fetch_schaefer_labels_cached(
    n_rois: int, yeo_networks: int, n_per_hemi: int
) -> tuple[np.ndarray, list[str]]:
    """Download (or load from nilearn cache) Schaefer fsaverage5 labels.

    Returns
    -------
    (vertex_labels, label_names)
        vertex_labels : np.ndarray, shape (n_per_hemi * 2,)
            Integer parcel index per vertex (0 = background).
        label_names : list[str]
            Parcel name strings, 1-indexed (label_names[0] = parcel 1).
    """
    from nilearn import datasets as nlds  # noqa: PLC0415
    from nilearn.surface import load_surf_data  # noqa: PLC0415
    import glob  # noqa: PLC0415
    import os  # noqa: PLC0415

    surf_atlas = nlds.fetch_atlas_schaefer_2018(
        n_rois=n_rois,
        yeo_networks=yeo_networks,
        resolution_mm=1,
    )
    label_bytes: list = list(surf_atlas.labels)
    label_names = [
        lb.decode() if isinstance(lb, bytes) else lb
        for lb in label_bytes
    ]

    cache_dir = os.path.expanduser("~/nilearn_data")
    gifti_files = glob.glob(
        f"{cache_dir}/**/*Schaefer*{n_rois}*fsaverage5*label*.gii",
        recursive=True,
    )
    if not gifti_files:
        raise RuntimeError(
            "fsaverage5 surface gifti files for Schaefer atlas not found. "
            "Run `nilearn.datasets.fetch_atlas_schaefer_2018()` with internet access."
        )

    lh_files = sorted(f for f in gifti_files if "_lh" in f.lower() or "/L." in f)
    rh_files = sorted(f for f in gifti_files if "_rh" in f.lower() or "/R." in f)
    if not (lh_files and rh_files):
        raise RuntimeError(
            "Could not find both left- and right-hemisphere gifti files for "
            f"Schaefer {n_rois} fsaverage5 atlas."
        )

    lh_data = load_surf_data(lh_files[0]).astype(int)
    rh_data = load_surf_data(rh_files[0]).astype(int)
    rh_data_offset = np.where(rh_data > 0, rh_data + n_rois // 2, 0)
    vertex_labels = np.concatenate([lh_data, rh_data_offset])
    return vertex_labels, label_names
