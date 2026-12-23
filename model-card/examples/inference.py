"""Run one 32 ms 16 kHz mono frame through the exported model."""
from pathlib import Path
import numpy as np
import onnxruntime as ort

MODEL = Path(__file__).resolve().parents[1] / 'thuli-vad-multilingual.onnx'
session = ort.InferenceSession(str(MODEL), providers=['CPUExecutionProvider'])


def speech_score(samples):
    """Return a speech score; samples must be normalized 16 kHz mono audio."""
    samples = np.asarray(samples, dtype=np.float32)
    if samples.shape != (512,) or not np.isfinite(samples).all() or np.any(np.abs(samples) > 1):
        raise ValueError('Expected 512 finite samples in [-1, 1] at 16 kHz')
    return float(session.run(['speech_probability'], {'audio': samples[None, :]})[0][0])


if __name__ == '__main__':
    # Replace with real, properly resampled microphone or file audio.
    print('Silence score:', speech_score(np.zeros(512, dtype=np.float32)))
