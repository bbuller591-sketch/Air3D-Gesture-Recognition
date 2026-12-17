#!/usr/bin/env python3
"""Deterministic unit tests for the streaming reliability gate."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from src.reliability_gate import GateConfig, ReliabilityGate


def probs(class_id, confidence=0.9, num_classes=15):
    p = np.full(num_classes, (1.0 - confidence) / (num_classes - 1))
    p[class_id] = confidence
    return p


def main():
    cfg = GateConfig(
        num_classes=15,
        enter_threshold=0.7,
        exit_threshold=0.4,
        no_gesture_threshold=0.55,
        min_margin=0.2,
        confirm_frames=3,
        release_frames=2,
        cooldown_frames=5,
    )
    gate = ReliabilityGate(cfg)

    # Two stable windows are not enough; the third triggers exactly once.
    assert not gate.update(probs(3), 10)["triggered"]
    assert not gate.update(probs(3), 18)["triggered"]
    out = gate.update(probs(3), 26)
    assert out["triggered"] and out["class_id"] == 3

    # A sustained gesture cannot fire repeatedly.
    for i in range(27, 40):
        assert not gate.update(probs(3), i)["triggered"]
    assert gate.state.total_triggers == 1

    # Two stable background windows re-arm the gate.
    gate.update(probs(0), 40)
    gate.update(probs(0), 48)
    assert gate.state.armed

    # Low confidence and low margin do not trigger.
    assert not gate.update(probs(4, 0.45), 56)["triggered"]
    ambiguous = np.zeros(15)
    ambiguous[5], ambiguous[6] = 0.46, 0.44
    assert not gate.update(ambiguous, 64)["triggered"]

    # Quality gate blocks otherwise confident predictions.
    gate.config.min_quality = 0.8
    blocked = gate.update(probs(7), 72, quality_score=0.2)
    assert not blocked["triggered"] and blocked["reason"] == "low_quality"

    # Noisy class switching resets the consecutive confirmation streak.
    gate.config.min_quality = 0.0
    gate.reset()
    gate.update(probs(3), 0)
    gate.update(probs(4), 1)
    out = gate.update(probs(3), 2)
    assert not out["triggered"] and out["candidate_streak"] == 1

    # Release-based re-arming allows a new command without a perfect NOG window.
    release_gate = ReliabilityGate(GateConfig(
        num_classes=15,
        enter_threshold=0.7,
        exit_threshold=0.4,
        min_margin=0.1,
        confirm_frames=1,
        release_frames=2,
        cooldown_frames=5,
        require_no_gesture_rearm=False,
    ))
    assert release_gate.update(probs(3), 0)["triggered"]
    release_gate.update(probs(4), 1)
    out = release_gate.update(probs(4), 2)
    assert not out["triggered"] and release_gate.state.armed
    out = release_gate.update(probs(4), 6)
    assert out["triggered"] and out["class_id"] == 4

    print("ReliabilityGate tests: PASS")


if __name__ == "__main__":
    main()
