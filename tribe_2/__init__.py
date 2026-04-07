"""
TRIBE v2 E-Learning Cognitive Load Optimization Pipeline.

Wraps the facebook/tribev2 fMRI-prediction model to analyze educational
content variants and score them on Intrinsic, Extraneous, and Germane
cognitive load dimensions.
"""

__all__ = ["TribeInferenceEngine", "ELearningOptimizationPipeline"]

from tribe_2.inference import TribeInferenceEngine
from tribe_2.pipeline import ELearningOptimizationPipeline
