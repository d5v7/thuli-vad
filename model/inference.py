"""Server-side ONNX inference for one already-normalized audio frame."""
import numpy as np
from . import FRAME_SAMPLES


class Detector:
    def __init__(self, model_path):
        import onnxruntime as ort
        self.session = ort.InferenceSession(str(model_path), providers=['CPUExecutionProvider'])

    def probability(self, audio):
        frame = np.asarray(audio, dtype=np.float32)
        if frame.shape != (FRAME_SAMPLES,) or not np.isfinite(frame).all() or np.any(np.abs(frame) > 1):
            raise ValueError('Expected 512 finite mono samples in [-1, 1] at 16 kHz')
        return float(self.session.run(['speech_probability'], {'audio': frame[None, :]})[0][0])
