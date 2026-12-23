"""Stream a pinned Hugging Face dataset into bounded, teacher-labeled frame shards."""
import argparse
import hashlib
import io
import json
import math
import re
from pathlib import Path

import numpy as np
from . import FRAME_SAMPLES, SAMPLE_RATE


def split_for_speaker(namespace, speaker, seed=42):
    """Assign every recording from a speaker to the same deterministic split."""
    if speaker is None or not str(speaker).strip():
        raise ValueError('Speaker/group identifier is required; do not split anonymous clips')
    digest = hashlib.sha256(f'{seed}\0{namespace}\0{speaker}'.encode()).digest()
    bucket = int.from_bytes(digest[:8], 'big') % 100
    return 'train' if bucket < 80 else ('validation' if bucket < 90 else 'test')


def frame_labels(length, intervals):
    """Label frames with >=50% overlap with teacher speech intervals."""
    labels = np.zeros(length // FRAME_SAMPLES, dtype=np.uint8)
    for index in range(len(labels)):
        start, end = index * FRAME_SAMPLES, (index + 1) * FRAME_SAMPLES
        overlap = sum(max(0, min(end, b) - max(start, a)) for a, b in intervals)
        labels[index] = int(overlap >= FRAME_SAMPLES / 2)
    return labels


def get_field(row, path):
    value = row
    for part in path.split('.'):
        if not isinstance(value, dict) or part not in value:
            raise ValueError(f'Missing field {path!r}; inspect dataset schema and pass the correct field')
        value = value[part]
    return value


def decode_audio(value):
    import soundfile as sf
    from scipy.signal import resample_poly
    if isinstance(value, dict) and 'array' in value:
        audio, rate = np.asarray(value['array']), value['sampling_rate']
    else:
        source = io.BytesIO(value['bytes']) if value.get('bytes') is not None else value['path']
        audio, rate = sf.read(source, dtype='float32', always_2d=False)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if audio.ndim != 1 or not np.isfinite(audio).all() or rate <= 0:
        raise ValueError('Invalid audio')
    if rate != SAMPLE_RATE:
        divisor = math.gcd(int(rate), SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // divisor, int(rate) // divisor).astype(np.float32)
    return np.clip(audio, -1, 1)


class ShardWriter:
    def __init__(self, output, shard_frames=4096):
        self.output = Path(output)
        self.limit = shard_frames
        self.buffers = {s: [] for s in ('train', 'validation', 'test')}
        self.sizes = {s: 0 for s in self.buffers}
        self.counts = {s: 0 for s in self.buffers}
        self.totals = {s: 0 for s in self.buffers}

    def add(self, split, audio, labels):
        pos = 0
        while pos < len(labels):
            count = min(self.limit - self.sizes[split], len(labels) - pos)
            self.buffers[split].append((audio[pos:pos + count].copy(), labels[pos:pos + count].copy()))
            self.sizes[split] += count
            pos += count
            if self.sizes[split] == self.limit:
                self.flush(split)

    def flush(self, split):
        if not self.sizes[split]:
            return
        directory = self.output / split
        directory.mkdir(parents=True, exist_ok=True)
        chunks = self.buffers[split]
        np.savez_compressed(directory / f'{self.counts[split]:05d}.npz',
                            audio=np.concatenate([x for x, _ in chunks]),
                            labels=np.concatenate([y for _, y in chunks]))
        self.totals[split] += self.sizes[split]
        self.counts[split] += 1
        self.buffers[split], self.sizes[split] = [], 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--revision', required=True, help='Immutable 40-character Hugging Face commit SHA')
    p.add_argument('--source-split', default='train')
    p.add_argument('--language', required=True)
    p.add_argument('--speaker-field', default='speaker_id')
    p.add_argument('--recording-field', required=True, help='Original recording ID; must group all related clips')
    p.add_argument('--audio-field', default='audio')
    p.add_argument('--output', required=True, help='New, empty output directory for this source/config')
    p.add_argument('--max-hours', type=float, default=5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--shuffle-buffer', type=int, default=1000, help='Streaming shuffle buffer size')
    args = p.parse_args()
    if not re.fullmatch(r'[0-9a-f]{40}', args.revision):
        p.error('revision must be an immutable 40-character commit SHA')
    if not math.isfinite(args.max_hours) or args.max_hours <= 0:
        p.error('max-hours must be positive and finite')
    if args.shuffle_buffer < 1:
        p.error('shuffle-buffer must be positive')
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        p.error('output must be a new or empty directory')
    from datasets import Audio, load_dataset
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad
    from importlib.metadata import version
    torch.set_num_threads(1)
    dataset = load_dataset(args.repo, args.config, split=args.source_split, revision=args.revision, streaming=True)
    dataset = dataset.cast_column(args.audio_field, Audio(decode=False))
    dataset = dataset.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)
    teacher = load_silero_vad(onnx=True)
    writer = ShardWriter(output)
    recording_splits = {}
    audio_splits = {}
    records = []
    seconds = 0.0
    clips = 0
    for row in dataset:
        speaker = get_field(row, args.speaker_field)
        recording = get_field(row, args.recording_field)
        if recording is None or not str(recording).strip():
            raise ValueError('Recording identifier is required')
        split = split_for_speaker(args.repo, speaker, args.seed)
        recording_key = str(recording)
        if recording_key in recording_splits and recording_splits[recording_key] != split:
            raise ValueError('A source recording crosses speaker splits; use a group identifier shared by all speakers')
        recording_splits[recording_key] = split
        audio = decode_audio(get_field(row, args.audio_field))
        remaining = int((args.max_hours * 3600 - seconds) * SAMPLE_RATE)
        audio = audio[:remaining]
        frames = len(audio) // FRAME_SAMPLES
        if not frames:
            break
        audio = audio[:frames * FRAME_SAMPLES]
        audio_hash = hashlib.sha256(audio.tobytes()).hexdigest()
        if audio_hash in audio_splits and audio_splits[audio_hash] != split:
            raise ValueError('Duplicate audio crosses splits')
        audio_splits[audio_hash] = split
        records.append({'split': split, 'speaker_hash': hashlib.sha256(f'{args.repo}\0{speaker}'.encode()).hexdigest(),
                        'recording_hash': hashlib.sha256(f'{args.repo}\0{recording}'.encode()).hexdigest(),
                        'audio_hash': audio_hash, 'frames': frames})
        spans = get_speech_timestamps(torch.from_numpy(audio), teacher, sampling_rate=SAMPLE_RATE)
        labels = frame_labels(len(audio), [(s['start'], s['end']) for s in spans])
        writer.add(split, audio.reshape(-1, FRAME_SAMPLES), labels)
        seconds += len(audio) / SAMPLE_RATE
        clips += 1
        if seconds >= args.max_hours * 3600 - FRAME_SAMPLES / SAMPLE_RATE:
            break
    for split in writer.buffers:
        writer.flush(split)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {'source': args.repo, 'config': args.config, 'revision': args.revision,
                'source_split': args.source_split, 'language': args.language,
                'speaker_field': args.speaker_field, 'recording_field': args.recording_field,
                'audio_field': args.audio_field, 'seed': args.seed, 'shuffle_buffer': args.shuffle_buffer, 'seconds': seconds,
                'clips': clips, 'frames': writer.totals, 'labels': 'silero pseudo-labels, not human reviewed',
                'teacher': 'silero-vad ' + version('silero-vad')}
    (output / 'records.jsonl').write_text(''.join(json.dumps(record) + '\n' for record in records))
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
