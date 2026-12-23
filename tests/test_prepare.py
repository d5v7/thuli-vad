import numpy as np
import pytest
from model.prepare import ShardWriter, frame_labels, split_for_speaker


def test_speaker_split_is_stable_and_rejects_missing_id():
    assert split_for_speaker('source', 'speaker-1') == split_for_speaker('source', 'speaker-1')
    assert {split_for_speaker('source', str(i)) for i in range(1000)} == {'train', 'validation', 'test'}
    with pytest.raises(ValueError):
        split_for_speaker('source', None)


def test_teacher_frame_occupancy_and_shard_boundaries(tmp_path):
    labels = frame_labels(512 * 3 + 20, [(0, 255), (512, 768), (1024, 1536)])
    assert labels.tolist() == [0, 1, 1]
    writer = ShardWriter(tmp_path, shard_frames=2)
    writer.add('train', np.zeros((3, 512), dtype=np.float32), labels)
    writer.flush('train')
    files = sorted((tmp_path / 'train').glob('*.npz'))
    assert len(files) == 2
    with np.load(files[0]) as data:
        assert data['audio'].shape == (2, 512)
        assert data['labels'].tolist() == [0, 1]
    with np.load(files[1]) as data:
        assert data['labels'].tolist() == [1]
    assert writer.totals['train'] == 3
