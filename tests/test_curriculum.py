"""Tests for CurriculumSequencer."""

import pytest

from tribe_2.scoring.curriculum import CourseModule, CurriculumSequencer


def _make_module(title: str, intrinsic: int = 50, extraneous: int = 30,
                 germane: int = 40, duration: float = 10.0) -> CourseModule:
    return CourseModule(
        title=title,
        format="video",
        duration_minutes=duration,
        intrinsic_load=intrinsic,
        extraneous_load=extraneous,
        germane_load=germane,
        acc_activation=0.1,
        engagement=60,
    )


@pytest.fixture
def seq():
    return CurriculumSequencer()


class TestEmptyModuleList:
    def test_analyze_empty(self, seq):
        # Should not raise; trajectory should be empty
        result = seq.analyze_sequence([])
        assert result["fatigue_trajectory"] == []
        assert result["derailment_warning"] is False
        assert result["derailment_module"] is None

    def test_resequence_empty(self, seq):
        result = seq.resequence([])
        assert result["original_sequence"] == []
        assert result["optimized_sequence"] == []
        assert result["reset_positions"] == []

    def test_sort_modules_empty(self, seq):
        # hi = -1 path: must return empty list, not crash
        result = seq._sort_modules([])
        assert result == []


class TestSingleModule:
    def test_analyze_single(self, seq):
        mod = _make_module("Solo")
        result = seq.analyze_sequence([mod])
        assert len(result["fatigue_trajectory"]) == 1
        assert result["fatigue_trajectory"][0]["fatigue_pct"] >= 0

    def test_resequence_single(self, seq):
        mod = _make_module("Solo")
        result = seq.resequence([mod])
        assert len(result["optimized_sequence"]) == 1


class TestFatigueMath:
    def test_fatigue_accumulates(self, seq):
        """20-minute high-load module should accumulate noticeable fatigue."""
        mod = _make_module("Heavy", intrinsic=80, extraneous=60, germane=20, duration=20.0)
        result = seq.analyze_sequence([mod])
        assert result["fatigue_trajectory"][0]["fatigue_pct"] > 0

    def test_fatigue_zero_duration_module(self, seq):
        mod = _make_module("Instant", duration=0.0)
        result = seq.analyze_sequence([mod])
        assert result["fatigue_trajectory"][0]["fatigue_pct"] == 0.0

    def test_fatigue_reduced_after_resequence(self, seq):
        """Resequenced peak fatigue must be ≤ original peak fatigue."""
        modules = [
            _make_module("A", intrinsic=90, extraneous=80, germane=10, duration=15.0),
            _make_module("B", intrinsic=85, extraneous=75, germane=15, duration=15.0),
            _make_module("C", intrinsic=20, extraneous=10, germane=80, duration=10.0),
            _make_module("D", intrinsic=15, extraneous=10, germane=85, duration=10.0),
            _make_module("E", intrinsic=80, extraneous=70, germane=20, duration=15.0),
        ]
        result = seq.resequence(modules)
        imp = result["improvement_summary"]
        assert imp["optimized_peak_fatigue_pct"] <= imp["original_peak_fatigue_pct"]


class TestCompositeLoad:
    def test_composite_load_range(self):
        mod = _make_module("Test", intrinsic=50, extraneous=50, germane=50)
        # composite_load should be in a reasonable range
        assert 0 <= mod.composite_load <= 100

    def test_high_germane_reduces_composite(self):
        hi_germane = _make_module("HG", intrinsic=50, extraneous=50, germane=90)
        lo_germane = _make_module("LG", intrinsic=50, extraneous=50, germane=10)
        assert hi_germane.composite_load < lo_germane.composite_load


class TestResetStimuli:
    def test_default_resets_have_required_keys(self, seq):
        modules = [_make_module(f"M{i}") for i in range(5)]
        _, stimuli = seq._plan_resets(modules, llm_advisor=None)
        for rs in stimuli:
            assert "title" in rs
            assert "type" in rs

    def test_no_resets_for_tiny_sequence(self, seq):
        modules = [_make_module("M1"), _make_module("M2")]
        positions, stimuli = seq._plan_resets(modules, llm_advisor=None)
        assert positions == []
        assert stimuli == []
