"""Probability calibration and stateful speech decisions.

Calibration frames must contain representative background audio without speech.
"""
import math


class SpeechDecision:
    def __init__(self, start_threshold=0.5, end_threshold=0.35, start_frames=2, end_frames=5):
        if not 0 <= end_threshold < start_threshold <= 1:
            raise ValueError('Expected 0 <= end_threshold < start_threshold <= 1')
        if any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in (start_frames, end_frames)):
            raise ValueError('Frame counts must be positive integers')
        self.start_threshold = self._base_start = float(start_threshold)
        self.end_threshold = self._base_end = float(end_threshold)
        self.start_frames, self.end_frames = start_frames, end_frames
        self.reset()

    def reset(self):
        """Clear detection state without changing calibrated thresholds."""
        self.is_speech = False
        self._count = 0

    def calibrate(self, probabilities):
        """Set thresholds from at least 10 speech-free background probabilities.

        Uses the 95th percentile plus a margin, capped at 0.95. This is a
        heuristic, not a guarantee of a particular false-positive rate.
        """
        values = list(probabilities)
        if len(values) < 10 or any(not math.isfinite(p) or not 0 <= p <= 1 for p in values):
            raise ValueError('Expected at least 10 finite probabilities in [0, 1]')
        values.sort()
        noise = values[math.ceil(0.95 * len(values)) - 1]
        self.start_threshold = max(self._base_start, min(0.95, noise + 0.05))
        self.end_threshold = max(self._base_end, self.start_threshold - (self._base_start - self._base_end))
        self.reset()
        return self.start_threshold, self.end_threshold

    def update(self, probability):
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError('Expected a finite probability in [0, 1]')
        crossing = probability < self.end_threshold if self.is_speech else probability >= self.start_threshold
        self._count = self._count + 1 if crossing else 0
        required = self.end_frames if self.is_speech else self.start_frames
        if self._count >= required:
            self.is_speech = not self.is_speech
            self._count = 0
        return self.is_speech
