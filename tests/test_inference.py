import sys
import types
import numpy as np
import pytest
from model.inference import Detector


class FakeSession:
    def __init__(self, path, providers):
        assert providers == ['CPUExecutionProvider']

    def run(self, outputs, feeds):
        assert outputs == ['speech_probability']
        assert feeds['audio'].shape == (1, 512)
        assert feeds['audio'].dtype == np.float32
        return [np.array([0.25], dtype=np.float32)]


def test_detector_contract(monkeypatch):
    monkeypatch.setitem(sys.modules, 'onnxruntime', types.SimpleNamespace(InferenceSession=FakeSession))
    detector = Detector('model.onnx')
    assert detector.probability(np.zeros(512)) == 0.25
    for frame in (np.zeros(511), np.full(512, np.nan), np.full(512, 1.1)):
        with pytest.raises(ValueError):
            detector.probability(frame)


def test_calibration_and_hysteresis():
    from model.decision import SpeechDecision
    decision = SpeechDecision(start_frames=2, end_frames=3)
    assert decision.calibrate([0.6] * 19 + [1.0]) == pytest.approx((0.65, 0.5))
    assert [decision.update(p) for p in [0.7, 0.7, 0.4, 0.6, 0.4, 0.4, 0.4]] == [False, True, True, True, True, True, False]
    assert decision.calibrate([0.1] * 10) == pytest.approx((0.5, 0.35))
    assert decision.calibrate([1.0] * 10) == pytest.approx((0.95, 0.8))
    for values in ([0.1] * 9, [float('nan')] * 10, [1.1] * 10):
        with pytest.raises(ValueError):
            decision.calibrate(values)
    with pytest.raises(ValueError):
        decision.update(float('nan'))


def test_stream_handles_chunk_boundaries_and_reset():
    from model.decision import SpeechDecision
    from model.stream import StreamDetector

    class Stub:
        def probability(self, frame):
            assert frame.shape == (512,)
            return float(frame[0])

    stream = StreamDetector(Stub(), SpeechDecision(start_frames=1, end_frames=1))
    assert stream.process(np.full(200, 0.8)) == []
    results = stream.process(np.r_[np.full(312, 0.8), np.full(512, 0.1), np.zeros(20)])
    assert [r['sample_offset'] for r in results] == [0, 512]
    assert [r['is_speech'] for r in results] == [True, False]
    assert stream.flush() == 20
    stream.reset()
    assert stream.process(np.ones(512))[0]['sample_offset'] == 0
    with pytest.raises(ValueError):
        stream.process([float('nan')])


def test_evaluation_reports_energy_baseline(monkeypatch, tmp_path, capsys):
    import json
    from model.evaluate import main
    path = tmp_path / 'heldout.npz'
    np.savez(path, audio=np.stack([np.zeros(512), np.full(512, 0.5)]), labels=np.array([0, 1]))
    monkeypatch.setitem(sys.modules, 'onnxruntime', types.SimpleNamespace(InferenceSession=FakeSession))
    monkeypatch.setattr(sys, 'argv', ['thuli-evaluate', '--model', 'model.onnx', '--data', str(path),
                                    '--threshold', '0.5', '--energy-threshold', '0.2'])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report['frames'] == 2
    assert report['energy_baseline']['f1'] == 1.0
    assert report['fn'] == 1
