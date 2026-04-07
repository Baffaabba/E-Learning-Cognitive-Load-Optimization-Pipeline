"""
CurriculumSequencer — Prompt 5 implementation.

Models cumulative cognitive fatigue using TRIBE v2's predicted ACC
(anterior cingulate cortex) activation as the fatigue proxy:

  Fatigue model (from spec):
    Cumulative ACC activation across a 90-minute session degrades
    attention by approximately 12% per 20 minutes without a reset stimulus.

The sequencer:
  1. Predicts at which module cognitive fatigue will peak and derail retention.
  2. Re-sequences modules to distribute load evenly (alternating high-/low-load).
  3. Recommends 2 "reset stimuli" that re-engage the ventral attention network.
  4. Generates an optimized curriculum with per-placement rationale.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, TypedDict

import numpy as np

from tribe_2.config import DEFAULT_CONFIG


@dataclass
class CourseModule:
    """Describes one e-learning module with its pre-scored cognitive load."""
    title: str
    format: str = ""
    duration_minutes: float = 10.0
    intrinsic_load: int = 50   # 0–100 (from CognitiveLoadScorer)
    extraneous_load: int = 30  # 0–100
    germane_load: int = 40     # 0–100
    acc_activation: float = 0.0  # mean ACC ROI activation from TRIBE v2
    engagement: int = 60       # 0–100

    @property
    def composite_load(self) -> float:
        """Single cognitive demand metric used for sequencing."""
        cfg = DEFAULT_CONFIG
        return (
            cfg.COMPOSITE_INTRINSIC_W * self.intrinsic_load
            + cfg.COMPOSITE_EXTRANEOUS_W * self.extraneous_load
            + cfg.COMPOSITE_GERMANE_PENALTY_W * (100 - self.germane_load)
        )


class ResetStimulus(TypedDict):
    """A short interlude designed to re-engage the ventral attention network."""
    title: str
    type: str              # "story" | "visual_analogy" | "humor" | "reflection"
    duration_minutes: float
    rationale: str


class CurriculumSequencer:
    """Optimize a course module sequence using the ACC fatigue model.

    Parameters
    ----------
    session_duration_minutes : float
        Total session length in minutes (default 90, matching the spec).
    degradation_pct_per_20min : float
        Attention degradation rate per 20-minute window without a reset
        (default 12%, from the spec).
    reset_recovery_pct : float
        How much a reset stimulus recovers cumulative fatigue (0–100).
    """

    def __init__(
        self,
        session_duration_minutes: float = DEFAULT_CONFIG.SESSION_MINUTES,
        degradation_pct_per_20min: float = DEFAULT_CONFIG.DEGRADATION_PCT_PER_20MIN,
        reset_recovery_pct: float = DEFAULT_CONFIG.RESET_RECOVERY_PCT,
    ) -> None:
        self._session_minutes = session_duration_minutes
        self._degradation_rate = degradation_pct_per_20min / 20.0  # per minute
        self._recovery = reset_recovery_pct / 100.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze_sequence(
        self, modules: list[CourseModule]
    ) -> dict[str, Any]:
        """Predict fatigue trajectory for the current module order.

        Returns
        -------
        dict:
            fatigue_trajectory  : list[dict] — fatigue % at end of each module
            peak_fatigue_index  : int — index of module where fatigue peaks
            peak_fatigue_pct    : float
            derailment_warning  : bool — True if fatigue exceeds 60% before end
            derailment_module   : str | None
        """
        trajectory = self._simulate_fatigue(modules, resets=[])
        if not trajectory:
            return {
                "fatigue_trajectory": [],
                "peak_fatigue_index": 0,
                "peak_fatigue_module": None,
                "peak_fatigue_pct": 0.0,
                "derailment_warning": False,
                "derailment_module": None,
            }
        peak_idx = int(np.argmax([t["fatigue_pct"] for t in trajectory]))
        peak_pct = trajectory[peak_idx]["fatigue_pct"]
        derailment_idx = next(
            (i for i, t in enumerate(trajectory) if t["fatigue_pct"] >= DEFAULT_CONFIG.FATIGUE_DERAILMENT_THRESHOLD),
            None,
        )

        return {
            "fatigue_trajectory": trajectory,
            "peak_fatigue_index": peak_idx,
            "peak_fatigue_module": modules[peak_idx].title if modules else None,
            "peak_fatigue_pct": round(peak_pct, 1),
            "derailment_warning": derailment_idx is not None,
            "derailment_module": modules[derailment_idx].title if derailment_idx is not None else None,
        }

    def resequence(
        self,
        modules: list[CourseModule],
        llm_advisor=None,
    ) -> dict[str, Any]:
        """Re-order modules to distribute cognitive load evenly.

        Strategy
        --------
        - Start with a moderate-load module to calibrate attention.
        - Alternate: high intrinsic → low extraneous / reflective.
        - Place highest-intrinsic conceptual content after a reset.
        - End with a low-load consolidation / practice module.

        Returns
        -------
        dict:
            original_sequence   : list of module titles
            optimized_sequence  : list[dict] (title + placement rationale)
            reset_positions     : list[int] — indices where resets are inserted
            reset_stimuli       : list[ResetStimulus]
            optimized_trajectory: fatigue trajectory after re-sequencing
            improvement_summary : dict
        """
        original_titles = [m.title for m in modules]
        ordered = self._sort_modules(modules)
        reset_positions, reset_stimuli = self._plan_resets(ordered, llm_advisor)

        opt_trajectory = self._simulate_fatigue(ordered, resets=reset_positions)
        orig_analysis = self.analyze_sequence(modules)

        optimized_sequence = []
        reset_idx_set = set(reset_positions)
        reset_count = 0
        for i, mod in enumerate(ordered):
            entry: dict[str, Any] = {
                "position": i + 1,
                "title": mod.title,
                "format": mod.format,
                "duration_minutes": mod.duration_minutes,
                "composite_load": round(mod.composite_load, 1),
                "rationale": self._placement_rationale(mod, i, ordered),
            }
            if i in reset_idx_set:
                rs = reset_stimuli[reset_count] if reset_count < len(reset_stimuli) else None
                if rs is not None:
                    entry["reset_stimulus_before"] = {
                        "title": rs["title"],
                        "type": rs["type"],
                        "duration_minutes": rs.get("duration_minutes", 3.0),
                        "rationale": rs.get("rationale", ""),
                    }
                    reset_count += 1
            optimized_sequence.append(entry)

        opt_peak = max((t["fatigue_pct"] for t in opt_trajectory), default=0)
        orig_peak = orig_analysis["peak_fatigue_pct"]

        return {
            "original_sequence": original_titles,
            "optimized_sequence": optimized_sequence,
            "reset_positions": reset_positions,
            "reset_stimuli": [
                {
                    "title": rs["title"],
                    "type": rs["type"],
                    "duration_minutes": rs.get("duration_minutes", 3.0),
                    "rationale": rs.get("rationale", ""),
                }
                for rs in reset_stimuli
            ],
            "optimized_fatigue_trajectory": opt_trajectory,
            "improvement_summary": {
                "original_peak_fatigue_pct": round(orig_peak, 1),
                "optimized_peak_fatigue_pct": round(opt_peak, 1),
                "fatigue_reduction_pct": round(orig_peak - opt_peak, 1),
                "original_derailment_warning": orig_analysis["derailment_warning"],
                "optimized_derailment_warning": any(
                    t["fatigue_pct"] >= DEFAULT_CONFIG.FATIGUE_DERAILMENT_THRESHOLD for t in opt_trajectory
                ),
            },
        }

    # ------------------------------------------------------------------
    # Internal: fatigue simulation
    # ------------------------------------------------------------------

    def _simulate_fatigue(
        self,
        modules: list[CourseModule],
        resets: list[int],
    ) -> list[dict[str, Any]]:
        """Simulate ACC-based fatigue accumulation across a session."""
        fatigue_pct = 0.0
        elapsed = 0.0
        trajectory = []
        reset_set = set(resets)

        for i, mod in enumerate(modules):
            if i in reset_set:
                # Apply reset recovery before this module
                fatigue_pct = max(0.0, fatigue_pct * (1.0 - self._recovery))

            # Fatigue accrues proportional to module duration and load
            load_factor = mod.composite_load / 100.0
            accrual = self._degradation_rate * mod.duration_minutes * load_factor
            # High-ACC-activation modules accrue fatigue faster
            acc_factor = 1.0 + max(mod.acc_activation * 2.0, 0.0)
            fatigue_pct = min(100.0, fatigue_pct + accrual * acc_factor)
            elapsed += mod.duration_minutes

            trajectory.append({
                "module_index": i,
                "module_title": mod.title,
                "elapsed_minutes": round(elapsed, 1),
                "fatigue_pct": round(fatigue_pct, 1),
                "attention_remaining_pct": round(max(0.0, 100.0 - fatigue_pct), 1),
                "reset_applied_before": i in reset_set,
            })
        return trajectory

    # ------------------------------------------------------------------
    # Internal: sequencing strategy
    # ------------------------------------------------------------------

    def _sort_modules(self, modules: list[CourseModule]) -> list[CourseModule]:
        """Interleave high- and low-load modules for balanced distribution."""
        sorted_by_load = sorted(modules, key=lambda m: m.composite_load)
        # Interleave: pick from low end, then high end alternately
        result: list[CourseModule] = []
        lo, hi = 0, len(sorted_by_load) - 1
        take_high = False
        while lo <= hi:
            if lo == hi:
                result.append(sorted_by_load[lo])
                break
            if take_high:
                result.append(sorted_by_load[hi])
                hi -= 1
            else:
                result.append(sorted_by_load[lo])
                lo += 1
            take_high = not take_high
        return result

    def _plan_resets(
        self,
        ordered: list[CourseModule],
        llm_advisor=None,
    ) -> tuple[list[int], list[ResetStimulus]]:
        """Place exactly 2 resets at the points of highest fatigue accumulation."""
        if len(ordered) < 3:
            return [], []

        # Simulate without resets to find natural peak windows
        traj = self._simulate_fatigue(ordered, resets=[])

        # Find top-2 insertion points after the first third of the session
        start_idx = max(1, len(ordered) // 4)
        candidates = sorted(
            range(start_idx, len(ordered)),
            key=lambda i: traj[i]["fatigue_pct"],
            reverse=True,
        )
        # Pick two well-spaced positions
        pos1 = candidates[0] if candidates else len(ordered) // 3
        pos2 = next(
            (p for p in candidates if abs(p - pos1) >= 2),
            pos1 + 2 if pos1 + 2 < len(ordered) else pos1 - 2,
        )
        reset_positions = sorted({max(1, pos1), max(1, pos2)})

        stimuli = self._default_reset_stimuli(ordered, reset_positions)
        if llm_advisor is not None:
            try:
                suggested = llm_advisor.suggest_reset_stimuli(
                    modules=ordered,
                    reset_positions=reset_positions,
                    fatigue_trajectory=traj,
                )
                if isinstance(suggested, list) and len(suggested) >= 2:
                    stimuli = [
                        ResetStimulus(
                            title=s.get("title", stimuli[j]["title"]),
                            type=s.get("type", stimuli[j]["type"]),
                            duration_minutes=s.get("duration_minutes", 3.0),
                            rationale=s.get("rationale", ""),
                        )
                        for j, s in enumerate(suggested[:2])
                    ]
            except Exception:  # noqa: BLE001
                pass  # fall back to defaults

        return reset_positions, stimuli

    def _default_reset_stimuli(
        self,
        modules: list[CourseModule],
        positions: list[int],
    ) -> list[ResetStimulus]:
        """Generate two default reset stimuli without an LLM."""
        return [
            ResetStimulus(
                title="Quick Visual Analogy Break",
                type="visual_analogy",
                duration_minutes=3.0,
                rationale=(
                    "A simple, concrete visual analogy activates the ventral "
                    "attention network (VAN) without adding cognitive load, "
                    "allowing the ACC to recover from effort-monitoring fatigue."
                ),
            ),
            ResetStimulus(
                title="Relatable Story Moment",
                type="story",
                duration_minutes=2.5,
                rationale=(
                    "A short narrative segment re-engages the default mode "
                    "network in a controlled way, providing a restorative "
                    "mind-wandering window, after which the DAN can be "
                    "re-recruited more effectively."
                ),
            ),
        ]

    @staticmethod
    def _placement_rationale(
        mod: CourseModule, position: int, all_modules: list[CourseModule]
    ) -> str:
        avg_load = (
            sum(m.composite_load for m in all_modules) / len(all_modules)
            if all_modules else 50.0
        )
        load_label = (
            "high-demand conceptual" if mod.composite_load > avg_load * 1.15
            else "low-demand consolidation" if mod.composite_load < avg_load * 0.85
            else "moderate-load"
        )
        if position == 0:
            return f"Opening with a {load_label} module calibrates attention before peak demand."
        if position == len(all_modules) - 1:
            return f"Closing with this {load_label} module allows schema consolidation under low fatigue."
        return (
            f"Position {position + 1}: {load_label} module "
            f"(composite load {mod.composite_load:.0f}/100) placed to "
            + ("absorb remaining capacity after the preceding lighter module."
               if mod.composite_load > avg_load
               else "allow recovery before the next high-load segment.")
        )
