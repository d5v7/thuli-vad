"""Buffer 16 kHz audio into model frames and emit stateful decisions."""
import numpy as np
from . import FRAME_SAMPLES
from .decision import SpeechDecision


class StreamDetector:
    def __init__(self, detector, decision=None):
        self.detector = detector
        self.decision = decision if decision is not None else SpeechDecision()
        self._pending = np.empty(0, dtype=np.float32)
        self._offset = 0

    def reset(self):
        self._pending = np.empty(0, dtype=np.float32)
        self._offset = 0
        self.decision.reset()

    def process(self, samples):
        """Consume mono 16 kHz samples; return one result per complete frame.

        A result's sample offset identifies the beginning of its input frame;
        decision transitions occur at the end of that frame.
        """
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim != 1 or not np.isfinite(samples).all() or np.any(np.abs(samples) > 1):
            raise ValueError('Expected finite mono samples in [-1, 1] at 16 kHz')
        audio = np.concatenate((self._pending, samples))
        results = []
        for offset in range(0, len(audio) - FRAME_SAMPLES + 1, FRAME_SAMPLES):
            probability = self.detector.probability(audio[offset:offset + FRAME_SAMPLES])
            results.append({'sample_offset': self._offset,
                            'probability': probability, 'is_speech': self.decision.update(probability)})
            self._offset += FRAME_SAMPLES
        self._pending = audio[(len(audio) // FRAME_SAMPLES) * FRAME_SAMPLES:].copy()
        return results

    def flush(self):
        """Discard and return the number of incomplete samples at end of stream."""
        count = len(self._pending)
        self._offset += count
        self._pending = np.empty(0, dtype=np.float32)
        return count
