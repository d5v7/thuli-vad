"""Measure frame classification and inference latency on a labeled NPZ file."""
import argparse
import json
import time
import numpy as np
from . import FRAME_SAMPLES
from .inference import Detector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--data', required=True, help='Held-out labeled NPZ (audio and labels)')
    parser.add_argument('--threshold', type=float, default=0.5, help='Threshold fixed on validation data')
    parser.add_argument('--energy-threshold', type=float, help='Optional validation-tuned RMS baseline threshold')
    args = parser.parse_args()
    if args.energy_threshold is not None and not 0 <= args.energy_threshold <= 1:
        parser.error('energy threshold must be in [0, 1]')
    if not 0 <= args.threshold <= 1:
        parser.error('threshold must be in [0, 1]')
    with np.load(args.data, allow_pickle=False) as data:
        audio, labels = data['audio'], data['labels']
    if audio.ndim != 2 or audio.shape[1] != FRAME_SAMPLES or labels.shape != (len(audio),) or not len(audio) or not np.isin(labels, [0, 1]).all():
        raise ValueError('Expected nonempty audio [N, 512] and binary labels [N]')
    detector = Detector(args.model)
    detector.probability(audio[0])  # warm up separately from measurement
    times, predictions = [], []
    for frame in audio:
        start = time.perf_counter()
        probability = detector.probability(frame)
        times.append((time.perf_counter() - start) * 1000)
        predictions.append(probability >= args.threshold)
    predicted, truth = np.asarray(predictions), labels.astype(bool)
    tp = int(np.sum(predicted & truth))
    fp = int(np.sum(predicted & ~truth))
    fn = int(np.sum(~predicted & truth))
    tn = int(np.sum(~predicted & ~truth))
    ratio = lambda a, b: a / b if b else None
    report = {'frames': len(audio), 'threshold': args.threshold, 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
                      'precision': ratio(tp, tp + fp), 'recall': ratio(tp, tp + fn),
                      'f1': ratio(2 * tp, 2 * tp + fp + fn), 'false_positive_rate': ratio(fp, fp + tn),
                      'latency_ms_p50': float(np.percentile(times, 50)), 'latency_ms_p95': float(np.percentile(times, 95)),
                      'inference_real_time_factor': sum(times) / (len(audio) * 32)}
    if args.energy_threshold is not None:
        energy = np.sqrt(np.mean(np.square(audio.astype(np.float64)), axis=1)) >= args.energy_threshold
        etp, efp, efn = int(np.sum(energy & truth)), int(np.sum(energy & ~truth)), int(np.sum(~energy & truth))
        report['energy_baseline'] = {'threshold': args.energy_threshold, 'tp': etp, 'fp': efp, 'fn': efn,
                                     'precision': ratio(etp, etp + efp), 'recall': ratio(etp, etp + efn),
                                     'f1': ratio(2 * etp, 2 * etp + efp + efn)}
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
