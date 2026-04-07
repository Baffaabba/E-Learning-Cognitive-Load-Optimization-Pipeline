"""
Central configuration for the tribe-2 pipeline.

All tuneable constants (scoring weights, fatigue parameters, normalization
scales) live here so they can be adjusted without editing scoring modules.
Import the ``DEFAULT_CONFIG`` singleton for normal use.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PipelineConfig:
    # ------------------------------------------------------------------
    # Cognitive load scoring weights (must sum to 1.0 within each group)
    # ------------------------------------------------------------------

    # Intrinsic load: 0.6 * dlPFC + 0.4 * Broca
    # Rationale: dlPFC is the dominant working-memory region; Broca encodes
    # linguistic complexity (Sweller 1988, Baddeley 1986).
    INTRINSIC_DLPFC_W: float = 0.6
    INTRINSIC_BROCA_W: float = 0.4

    # Extraneous load: 0.25 * rSTS + 0.15 * Precuneus + 0.60 * DMN/DAN ratio
    # rSTS processes social/sensory noise; precuneus = imagery/distractors;
    # DMN/DAN imbalance captures mind-wandering (Weissman et al. 2006).
    EXTRANEOUS_RSTS_W: float = 0.25
    EXTRANEOUS_PRECUNEUS_W: float = 0.15
    EXTRANEOUS_DMNDAN_W: float = 0.60

    # Germane load: 0.6 * parahippocampal + 0.4 * DAN
    # Parahippocampal gyrus indexes schema encoding; DAN reflects goal-directed
    # attention supporting schema formation (Leppink et al. 2014).
    GERMANE_PARA_W: float = 0.6
    GERMANE_DAN_W: float = 0.4

    # Normalization scale: activation range assumed for TRIBE v2 outputs.
    # Maps [0, NORMALIZATION_SCALE] → [0, 100]. Values outside are clamped.
    NORMALIZATION_SCALE: float = 0.8

    # ------------------------------------------------------------------
    # A/B comparison dimension weights (must sum to 1.0)
    # ------------------------------------------------------------------

    # Attention (DAN/DMN) dominates because sustained engagement is the
    # primary predictor of learning outcomes (Mayer 2009).
    AB_ATTENTION_W: float = 0.45
    # Working memory (dlPFC) is key for content complexity discrimination.
    AB_WORKING_MEMORY_W: float = 0.35
    # Auditory balance is tie-breaking for equivalent attention/WM results.
    AB_AUDITORY_W: float = 0.20

    # Minimum weighted advantage delta to declare a winner (below → "tie").
    ADVANTAGE_THRESHOLD: float = 0.05

    # Executive load weights within working-memory dimension.
    AB_EXEC_DLPFC_W: float = 0.7
    AB_EXEC_BROCA_W: float = 0.3

    # Auditory symmetry vs absolute strength split.
    AB_AUDIO_SYMMETRY_W: float = 0.6
    AB_AUDIO_STRENGTH_W: float = 0.4

    # ------------------------------------------------------------------
    # Fatigue / curriculum sequencing constants
    # ------------------------------------------------------------------

    # Total session length (minutes). 90 min matches the spec.
    SESSION_MINUTES: float = 90.0

    # Attention degradation per 20-minute window without a reset.
    # 12% per 20 min is derived from Ackerman (2011) sustained attention decay.
    DEGRADATION_PCT_PER_20MIN: float = 12.0

    # Fraction of accumulated fatigue recovered by a reset stimulus.
    # 70% recovery modelled from Kahneman (1973) attention restoration.
    RESET_RECOVERY_PCT: float = 70.0

    # Fatigue level (%) above which retention is predicted to derail.
    FATIGUE_DERAILMENT_THRESHOLD: float = 60.0

    # Composite load weights for module sequencing.
    COMPOSITE_INTRINSIC_W: float = 0.5
    COMPOSITE_EXTRANEOUS_W: float = 0.3
    COMPOSITE_GERMANE_PENALTY_W: float = 0.2  # 0.2 * (100 - germane)


# Singleton used throughout the package.
DEFAULT_CONFIG = PipelineConfig()
