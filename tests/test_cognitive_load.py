"""Tests for CognitiveLoadScorer."""

import numpy as np
import pytest

from tribe_2.scoring.cognitive_load import CognitiveLoadScorer


@pytest.fixture
def scorer():
    return CognitiveLoadScorer()


def _all_zero_rois():
    return {
        "dlpfc": 0.0, "broca": 0.0, "rsts": 0.0, "precuneus": 0.0,
        "dan": 0.0, "dmn": 0.0, "parahippocampal": 0.0,
        "visual_cortex": 0.0, "auditory_cortex_left": 0.0,
        "auditory_cortex_right": 0.0, "acc": 0.0,
    }


class TestAllZeroActivations:
    def test_intrinsic_load_zero(self, scorer):
        s = scorer.score(_all_zero_rois())
        assert s["intrinsic_load"] == 0

    def test_extraneous_load_zero(self, scorer):
        s = scorer.score(_all_zero_rois())
        assert s["extraneous_load"] == 0

    def test_germane_load_zero(self, scorer):
        s = scorer.score(_all_zero_rois())
        assert s["germane_load"] == 0

    def test_engagement_valid_zero(self, scorer):
        # DAN=0, DMN=0 → ratio is eps/(2*eps) ≈ 0.5, not exactly 0
        s = scorer.score(_all_zero_rois())
        assert 0 <= s["engagement"] <= 100

    def test_all_scores_in_range(self, scorer):
        s = scorer.score(_all_zero_rois())
        for key in ("intrinsic_load", "extraneous_load", "germane_load", "engagement"):
            assert 0 <= s[key] <= 100, f"{key} out of range: {s[key]}"


class TestNegativeActivationsClamped:
    def test_negative_dlpfc_clamped(self, scorer):
        rois = _all_zero_rois()
        rois["dlpfc"] = -5.0
        rois["broca"] = -3.0
        s = scorer.score(rois)
        # Raw will be negative → clamped to 0
        assert s["intrinsic_load"] == 0

    def test_negative_dan_engagement_valid(self, scorer):
        rois = _all_zero_rois()
        rois["dan"] = -1.0
        rois["dmn"] = -1.0
        s = scorer.score(rois)
        assert 0 <= s["engagement"] <= 100

    def test_very_large_activation_clamped_100(self, scorer):
        rois = _all_zero_rois()
        rois["dlpfc"] = 1000.0
        rois["broca"] = 1000.0
        s = scorer.score(rois)
        assert s["intrinsic_load"] == 100


class TestArrayInputsCollapsed:
    def test_array_values_collapsed(self, scorer):
        rois = _all_zero_rois()
        rois["dlpfc"] = np.array([0.2, 0.4, 0.3])
        rois["broca"] = np.array([0.1, 0.1, 0.1])
        s = scorer.score(rois)
        assert 0 <= s["intrinsic_load"] <= 100

    def test_deterministic(self, scorer):
        rois = _all_zero_rois()
        rois["dlpfc"] = 0.3
        rois["dan"] = 0.5
        rois["dmn"] = 0.2
        s1 = scorer.score(rois)
        s2 = scorer.score(rois)
        assert s1 == s2


class TestTimeseries:
    def test_timeseries_shape(self, scorer):
        n_t = 10
        rois = {k: np.random.default_rng(0).random(n_t) for k in _all_zero_rois()}
        ts = scorer.score_timeseries(rois)
        for key in ("intrinsic_load", "extraneous_load", "germane_load", "engagement"):
            assert ts[key].shape == (n_t,), f"{key} wrong shape"
            assert np.all(ts[key] >= 0) and np.all(ts[key] <= 100)
