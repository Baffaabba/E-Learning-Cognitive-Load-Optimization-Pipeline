"""Tests for ROIMapper atlas fallback (no nilearn required)."""

from unittest.mock import patch

import numpy as np
import pytest

from tribe_2.roi.atlas import ROIMapper, ROI_NAMES


class TestROINames:
    def test_roi_names_nonempty(self):
        assert len(ROI_NAMES) > 0

    def test_roi_names_contains_core_rois(self):
        expected = {"dlpfc", "dan", "dmn", "broca", "acc", "precuneus"}
        assert expected.issubset(ROI_NAMES), f"Missing ROIs: {expected - ROI_NAMES}"


class TestFallbackRandom:
    """Force the atlas to use random fallback and verify sanity."""

    def _make_mapper(self):
        mapper = ROIMapper()
        return mapper

    def test_fallback_triggered_on_runtime_error(self):
        mapper = self._make_mapper()
        with patch(
            "tribe_2.roi.atlas._fetch_schaefer_labels_cached",
            side_effect=RuntimeError("No gifti files found"),
        ):
            mapper._vertex_indices = None  # force rebuild
            n_vertices = 20484
            fake_preds = np.ones((5, n_vertices), dtype=np.float32)
            roi_acts = mapper.get_roi_activations(fake_preds)

        assert set(roi_acts.keys()) == ROI_NAMES
        for roi, arr in roi_acts.items():
            assert arr.shape == (5,), f"{roi}: wrong shape"
            assert np.isfinite(arr).all(), f"{roi}: non-finite values"

    def test_fallback_roi_activations_nonzero(self):
        """With uniform preds=1, every ROI mean should be 1.0."""
        mapper = self._make_mapper()
        with patch(
            "tribe_2.roi.atlas._fetch_schaefer_labels_cached",
            side_effect=RuntimeError("forced fallback"),
        ):
            mapper._vertex_indices = None
            n_vertices = 20484
            fake_preds = np.ones((3, n_vertices), dtype=np.float32)
            roi_acts = mapper.get_roi_activations(fake_preds)

        for roi, arr in roi_acts.items():
            assert float(arr.mean()) == pytest.approx(1.0, abs=1e-5), (
                f"{roi}: expected mean ~1.0, got {arr.mean()}"
            )

    def test_fallback_deterministic(self):
        """Two mappers with forced fallback must produce identical indices."""
        n_vertices = 20484
        fake_preds = np.random.default_rng(7).random((4, n_vertices)).astype(np.float32)

        def _run_fallback():
            mapper = ROIMapper()
            with patch(
                "tribe_2.roi.atlas._fetch_schaefer_labels_cached",
                side_effect=RuntimeError("forced"),
            ):
                mapper._vertex_indices = None
                return mapper.get_mean_roi_activations(fake_preds)

        r1 = _run_fallback()
        r2 = _run_fallback()
        for roi in r1:
            assert r1[roi] == pytest.approx(r2[roi]), f"{roi} not deterministic"

    def test_fallback_oserror_also_handled(self):
        """OSError (e.g., permission denied) should also fall back gracefully."""
        mapper = self._make_mapper()
        with patch(
            "tribe_2.roi.atlas._fetch_schaefer_labels_cached",
            side_effect=OSError("permission denied"),
        ):
            mapper._vertex_indices = None
            fake_preds = np.ones((2, 20484), dtype=np.float32)
            roi_acts = mapper.get_roi_activations(fake_preds)

        assert set(roi_acts.keys()) == ROI_NAMES
