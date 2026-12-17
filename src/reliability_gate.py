"""Hysteresis- and event-aware command gate for streaming gesture predictions.

The gate is intentionally model-agnostic: it consumes per-window class
probabilities and an optional pose-quality score. Thresholds must be calibrated
on the validation subjects only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Union

import numpy as np


Threshold = Union[float, Mapping[int, float]]


@dataclass
class GateConfig:
    num_classes: int = 15
    no_gesture_id: int = 0
    enter_threshold: Threshold = 0.65
    exit_threshold: Threshold = 0.40
    no_gesture_threshold: float = 0.55
    min_margin: float = 0.08
    confirm_frames: int = 3
    release_frames: int = 2
    cooldown_frames: int = 12
    min_quality: float = 0.0
    require_no_gesture_rearm: bool = True


@dataclass
class GateState:
    candidate_class: int | None = None
    candidate_streak: int = 0
    active_class: int | None = None
    active_low_streak: int = 0
    no_gesture_streak: int = 0
    armed: bool = True
    last_trigger_frame: int | None = None
    total_triggers: int = 0


class ReliabilityGate:
    """Convert noisy frame/window probabilities into one-shot gesture events.

    A command fires only after a stable non-background prediction satisfies:
      1) class-specific entry confidence,
      2) top-1/top-2 probability margin,
      3) optional pose-quality threshold,
      4) consecutive confirmation windows,
      5) cooldown and re-arming constraints.

    After a trigger, the gate is disarmed. It can re-arm either after stable
    No-Gesture predictions (strict mode) or after the active class falls below
    its lower exit threshold for release_frames updates (release mode).
    """

    def __init__(self, config: GateConfig | None = None):
        self.config = config or GateConfig()
        if self.config.num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        if not 0 <= self.config.no_gesture_id < self.config.num_classes:
            raise ValueError("no_gesture_id is outside the class range")
        if self.config.confirm_frames < 1 or self.config.release_frames < 1:
            raise ValueError("confirm_frames and release_frames must be >= 1")
        self.state = GateState()

    @staticmethod
    def _threshold(value: Threshold, class_id: int, default: float) -> float:
        if isinstance(value, Mapping):
            return float(value.get(class_id, default))
        return float(value)

    def reset(self) -> None:
        self.state = GateState()

    def update(
        self,
        probabilities,
        frame_idx: int,
        quality_score: float = 1.0,
    ) -> dict:
        probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
        if probs.size != self.config.num_classes:
            raise ValueError(
                f"Expected {self.config.num_classes} probabilities, got {probs.size}"
            )
        if not np.isfinite(probs).all() or np.any(probs < 0):
            raise ValueError("Probabilities must be finite and non-negative")
        total = float(probs.sum())
        if total <= 0:
            raise ValueError("Probability vector must have positive sum")
        probs = probs / total
        if not np.isfinite(quality_score):
            raise ValueError("quality_score must be finite")

        order = np.argsort(probs)
        top_id = int(order[-1])
        confidence = float(probs[top_id])
        second = float(probs[order[-2]])
        margin = confidence - second
        no_id = self.config.no_gesture_id
        no_prob = float(probs[no_id])
        state = self.state

        # A stable background prediction re-arms one-shot commands.
        if no_prob >= self.config.no_gesture_threshold:
            state.no_gesture_streak += 1
        else:
            state.no_gesture_streak = 0
        if (
            self.config.require_no_gesture_rearm
            and state.no_gesture_streak >= self.config.release_frames
        ):
            state.armed = True
            state.active_class = None
            state.active_low_streak = 0
            state.candidate_class = None
            state.candidate_streak = 0

        # Maintain the active-class latch with a lower exit threshold.
        if state.active_class is not None:
            active_prob = float(probs[state.active_class])
            exit_thr = self._threshold(
                self.config.exit_threshold, state.active_class, 0.40
            )
            if active_prob < exit_thr or quality_score < self.config.min_quality:
                state.active_low_streak += 1
            else:
                state.active_low_streak = 0
            if state.active_low_streak >= self.config.release_frames:
                state.active_class = None
                state.active_low_streak = 0
                if not self.config.require_no_gesture_rearm:
                    state.armed = True

        candidate_ok = (
            top_id != no_id
            and confidence >= self._threshold(
                self.config.enter_threshold, top_id, 0.65
            )
            and margin >= self.config.min_margin
            and quality_score >= self.config.min_quality
        )

        if not state.armed:
            state.candidate_class = None
            state.candidate_streak = 0
            return {
                "triggered": False,
                "reason": "disarmed_until_no_gesture",
                "top_class": top_id,
                "confidence": confidence,
                "margin": margin,
                "quality": float(quality_score),
                "armed": False,
                "active_class": state.active_class,
            }

        if state.active_class is not None:
            state.candidate_class = None
            state.candidate_streak = 0
            return {
                "triggered": False,
                "reason": "active_latch",
                "top_class": top_id,
                "confidence": confidence,
                "margin": margin,
                "quality": float(quality_score),
                "armed": state.armed,
                "active_class": state.active_class,
            }

        if not candidate_ok:
            state.candidate_class = None
            state.candidate_streak = 0
            reason = (
                "no_gesture" if top_id == no_id
                else "low_quality" if quality_score < self.config.min_quality
                else "low_confidence" if confidence < self._threshold(
                    self.config.enter_threshold, top_id, 0.65
                )
                else "low_margin"
            )
            return {
                "triggered": False,
                "reason": reason,
                "top_class": top_id,
                "confidence": confidence,
                "margin": margin,
                "quality": float(quality_score),
                "armed": state.armed,
                "active_class": state.active_class,
            }

        if state.candidate_class == top_id:
            state.candidate_streak += 1
        else:
            state.candidate_class = top_id
            state.candidate_streak = 1

        cooldown_ok = (
            state.last_trigger_frame is None
            or frame_idx - state.last_trigger_frame >= self.config.cooldown_frames
        )
        if state.candidate_streak >= self.config.confirm_frames and cooldown_ok:
            state.active_class = top_id
            state.active_low_streak = 0
            state.armed = False
            state.no_gesture_streak = 0
            state.last_trigger_frame = int(frame_idx)
            state.total_triggers += 1
            state.candidate_class = None
            state.candidate_streak = 0
            return {
                "triggered": True,
                "reason": "confirmed",
                "class_id": top_id,
                "frame_idx": int(frame_idx),
                "confidence": confidence,
                "margin": margin,
                "quality": float(quality_score),
                "armed": False,
                "active_class": state.active_class,
                "trigger_index": state.total_triggers,
            }

        return {
            "triggered": False,
            "reason": "confirming",
            "top_class": top_id,
            "confidence": confidence,
            "margin": margin,
            "candidate_streak": state.candidate_streak,
            "armed": state.armed,
            "active_class": state.active_class,
        }


def replay_gate(probabilities, frame_indices, config: GateConfig | None = None, quality=None):
    """Replay a probability stream and return all gate outputs."""
    probabilities = np.asarray(probabilities)
    frame_indices = np.asarray(frame_indices)
    if len(probabilities) != len(frame_indices):
        raise ValueError("probabilities and frame_indices must have equal length")
    if quality is None:
        quality = np.ones(len(frame_indices), dtype=np.float32)
    if len(quality) != len(frame_indices):
        raise ValueError("quality must have the same length as frame_indices")
    gate = ReliabilityGate(config)
    return [
        gate.update(probabilities[i], int(frame_indices[i]), float(quality[i]))
        for i in range(len(frame_indices))
    ]
