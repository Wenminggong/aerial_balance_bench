"""Active directional feedback with a continuous, replayable working posterior."""

from .belief import ContinuousBelief, DirectionModel
from .numerics import NumericalConfig, NumericalError

__all__ = ["ContinuousBelief", "DirectionModel", "NumericalConfig", "NumericalError"]
