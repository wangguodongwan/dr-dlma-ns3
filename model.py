"""Compatibility entry point. Both experiments use the same model and training logic."""
from fig5.model import (
    STATE, CAPACITY, BATCH, WINDOW, Config, preset, configure, options, Nimble,
    advance, QNet, InsideRMS, Learner, Replay,
)