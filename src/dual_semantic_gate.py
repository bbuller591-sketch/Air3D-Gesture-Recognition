"""Online held-state and one-shot gesture decoding at 15 updates/s."""
from __future__ import annotations
import numpy as np


class DualSemanticGate:
    held = frozenset((1, 2))

    def __init__(self, enter=.65, exit_threshold=.35, confirm=3,
                 release_held=9, release_oneshot=3, cooldown=12):
        self.enter = enter
        self.exit = exit_threshold
        self.confirm = confirm
        self.held_release = release_held
        self.shot_release = release_oneshot
        self.cooldown = cooldown
        self.reset()

    def reset(self):
        self.active_class = None
        self.low = 0
        self.candidate = None
        self.streak = 0
        self.last_trigger = None
        self.count = 0
        self.filtered = None

    def update(self, probabilities, frame_idx, quality_score=1.0):
        p = np.asarray(probabilities, dtype=float)
        if p.shape != (15,) or not np.isfinite(p).all() or (p < 0).any() or p.sum() <= 0:
            raise ValueError('Expected 15 finite, nonnegative class scores with positive sum')
        if not np.isfinite(quality_score):
            raise ValueError('Expected finite landmark quality')
        p = p / p.sum()
        self.filtered = p if self.filtered is None else .65*self.filtered + .35*p
        top = int(p.argmax())
        conf = float(p[top])
        margin = conf - float(np.partition(p, -2)[-2])
        active = self.active_class
        if active is not None:
            self.low = self.low + 1 if p[active] < self.exit or quality_score <= 0 else 0
            release = self.held_release if active in self.held else self.shot_release
            if self.low >= release:
                self.active_class = None
                self.low = 0
        can_enter = (top != 0 and conf >= self.enter and quality_score >= .5
                     and (self.active_class is None or
                          (self.active_class in self.held and top != self.active_class)))
        if can_enter:
            self.streak = self.streak + 1 if top == self.candidate else 1
            self.candidate = top
        else:
            self.candidate = None
            self.streak = 0
        cooled = self.last_trigger is None or frame_idx - self.last_trigger >= self.cooldown
        trigger = self.streak >= self.confirm and cooled
        result = dict(triggered=trigger, top_class=top, confidence=conf, margin=margin,
                      quality=float(quality_score))
        if trigger:
            self.active_class = top
            self.last_trigger = int(frame_idx)
            self.count += 1
            self.low = self.streak = 0
            self.candidate = None
            result.update(class_id=top, frame_idx=int(frame_idx), trigger_index=self.count,
                          event_type='start' if top in self.held else 'one_shot', reason='confirmed')
        else:
            result['reason'] = ('active_latch' if self.active_class is not None
                                else 'confirming' if self.streak else 'idle')
        result.update(active_class=self.active_class, armed=self.active_class is None and cooled,
                      active_confidence=float(self.filtered[self.active_class]) if self.active_class else 0.)
        return result
