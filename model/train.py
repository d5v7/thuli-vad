"""Train a compact VAD from pre-split NPZ files or directories of NPZ shards."""
import argparse
import hashlib
import os
import tempfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from . import FRAME_SAMPLES
from .model import ThuliVAD


def load_data(path):
    with np.load(path, allow_pickle=False) as data:
        x = np.asarray(data['audio'], dtype=np.float32)
        y = np.asarray(data['labels'], dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != FRAME_SAMPLES or y.shape != (len(x),) or not len(x):
        raise ValueError('Expected nonempty audio [N, 512] and labels [N]')
    if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(np.abs(x) > 1) or not np.isin(y, [0, 1]).all():
        raise ValueError('Audio must be finite and in [-1, 1]; labels must be 0 or 1')
    return TensorDataset(torch.from_numpy(x), torch.from_numpy(y))


def shards(paths):
    result = []
    for entry in paths:
        path = Path(entry)
        if path.is_dir():
            result.extend(sorted(path.glob('*.npz')))
        elif path.is_file() and path.suffix == '.npz':
            result.append(path)
        else:
            raise ValueError(f'Not an NPZ file or shard directory: {path}')
    if not result:
        raise ValueError('No NPZ shards found')
    return result


def dataset_fingerprint(train_paths, valid_paths):
    digest = hashlib.sha256()
    for role, paths in (('train', train_paths), ('validation', valid_paths)):
        for path in paths:
            digest.update(role.encode() + b'\0' + str(path.resolve()).encode() + b'\0')
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(chunk)
    return digest.hexdigest()


def atomic_save(value, path):
    destination = Path(path)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix='.pt', delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        torch.save(value, temp_path)
        os.replace(temp_path, destination)
    finally:
        temp_path.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train', required=True, nargs='+', help='Training NPZ files or shard directories')
    p.add_argument('--validation', required=True, nargs='+', help='Speaker-disjoint validation files or directories')
    p.add_argument('--output', required=True, help='Best validation-loss weights')
    p.add_argument('--checkpoint', help='Resume checkpoint, saved after every epoch')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--epochs', type=int, default=20, help='Total epochs, including completed epochs')
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        p.error('epochs and batch size must be positive')
    if args.resume and not args.checkpoint:
        p.error('--resume requires --checkpoint')
    if args.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA requested but unavailable')
    device = torch.device('cuda' if args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available()) else 'cpu')
    train_paths, valid_paths = shards(args.train), shards(args.validation)
    if set(p.resolve() for p in train_paths) & set(p.resolve() for p in valid_paths):
        p.error('Training and validation must not contain the same shard')
    if args.checkpoint and Path(args.checkpoint).resolve() == Path(args.output).resolve():
        p.error('checkpoint and best weights must use different paths')
    fingerprint = dataset_fingerprint(train_paths, valid_paths)
    torch.manual_seed(args.seed)
    model = ThuliVAD().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss()
    best, start_epoch = float('inf'), 0
    if args.resume:
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        best, start_epoch = checkpoint['best'], checkpoint['epoch']
        if checkpoint.get('dataset_fingerprint') != fingerprint:
            p.error('resume requires the same training and validation shard paths and contents')
        if checkpoint['seed'] != args.seed:
            p.error('resume seed must match checkpoint')
    print(f'device={device} train_shards={len(train_paths)} validation_shards={len(valid_paths)}', flush=True)
    for epoch in range(start_epoch, args.epochs):
        # Epoch-specific generator makes resumed and uninterrupted shuffles match.
        generator = torch.Generator().manual_seed(args.seed + epoch)
        order = torch.randperm(len(train_paths), generator=generator).tolist()
        model.train()
        for index in order:
            data = load_data(train_paths[index])
            for audio, labels in DataLoader(data, batch_size=args.batch_size, shuffle=True, generator=generator):
                audio, labels = audio.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(audio), labels)
                loss.backward()
                optimizer.step()
        model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for path in valid_paths:
                for audio, labels in DataLoader(load_data(path), batch_size=args.batch_size):
                    audio, labels = audio.to(device), labels.to(device)
                    total += criterion(model(audio), labels).item() * len(audio)
                    count += len(audio)
        val = total / count
        print(f'epoch={epoch + 1} validation_loss={val:.6f}', flush=True)
        if val < best:
            best = val
            atomic_save(model.state_dict(), args.output)
        if args.checkpoint:
            atomic_save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                         'best': best, 'epoch': epoch + 1, 'seed': args.seed,
                         'dataset_fingerprint': fingerprint}, args.checkpoint)


if __name__ == '__main__':
    main()
