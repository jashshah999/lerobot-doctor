"""Tests for video integrity check."""

import json

import pytest

from lerobot_doctor.checks.videos import check_videos
from lerobot_doctor.dataset_loader import load_local
from lerobot_doctor.runner import Severity
from tests.conftest import create_dataset


def test_no_video_features(tmp_dataset):
    """Dataset without video features should pass."""
    ds = load_local(tmp_dataset)
    result = check_videos(ds)
    assert result.severity == Severity.PASS
    assert any("No video features" in m.message for m in result.messages)


def test_video_feature_declared_but_no_path(tmp_path):
    """Video feature declared but no video_path in info.json."""
    root = create_dataset(tmp_path / "dataset")
    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["features"]["observation.images.top"] = {"dtype": "video", "shape": [3, 480, 640], "names": None}
    info_path.write_text(json.dumps(info))
    ds = load_local(root)
    result = check_videos(ds)
    assert result.severity == Severity.FAIL
    assert any("video_path" in m.message for m in result.messages)


def test_video_files_missing(tmp_path):
    """Video feature and path declared but files don't exist."""
    root = create_dataset(tmp_path / "dataset")
    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["features"]["observation.images.top"] = {"dtype": "video", "shape": [3, 480, 640], "names": None}
    info["video_path"] = "videos/{video_key}/chunk-{episode_chunk:03d}/file-{episode_index:03d}.mp4"
    info_path.write_text(json.dumps(info))
    ds = load_local(root)
    result = check_videos(ds)
    assert result.severity == Severity.FAIL
    assert any("missing" in m.message.lower() for m in result.messages)


def test_no_info(tmp_path):
    """Can't check videos without info.json."""
    root = tmp_path / "empty"
    root.mkdir()
    (root / "meta").mkdir()
    ds = load_local(root)
    result = check_videos(ds)
    assert result.severity == Severity.FAIL


def test_consolidated_v3_video_shard_passes(tmp_path):
    """Many episodes in one MP4 shard must not trigger per-episode frame-count WARN."""
    from tests.conftest import create_consolidated_v3_dataset

    root = create_consolidated_v3_dataset(tmp_path / "dataset", n_episodes=4, n_frames_per_ep=8, fps=10)
    ds = load_local(root)
    result = check_videos(ds)
    assert result.severity == Severity.PASS
    mismatch_msgs = [
        m.message for m in result.messages
        if m.severity == Severity.WARN and "frames, expected" in m.message
    ]
    assert mismatch_msgs == []


def _edit_episode_meta(root, column, edit):
    """Rewrite one column of the v3 episode metadata in place."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    table = pq.read_table(path)
    values = [edit(ep, v) for ep, v in zip(table["episode_index"].to_pylist(), table[column].to_pylist())]
    table = table.set_column(table.schema.get_field_index(column), column, pa.array(values))
    pq.write_table(table, path)


def test_shifted_video_span_fails(tmp_path):
    """A span that starts late inside an intact shard reads the wrong frames, so it must FAIL."""
    from tests.conftest import create_consolidated_v3_dataset

    root = create_consolidated_v3_dataset(tmp_path / "dataset", n_episodes=4, n_frames_per_ep=8, fps=10)
    key = "videos/observation.images.front/from_timestamp"
    _edit_episode_meta(root, key, lambda ep, v: v + 0.3 if ep == 2 else v)
    result = check_videos(load_local(root))
    assert result.severity == Severity.FAIL
    msgs = [m.message for m in result.messages if m.severity == Severity.FAIL]
    assert any("doesn't match their length" in m and "episode 2" in m for m in msgs)


def test_episode_past_end_of_video_fails(tmp_path):
    """The last episode's frames are missing from the shard: name it instead of only a frame-count WARN."""
    from tests.conftest import create_consolidated_v3_dataset, write_minimal_mp4

    root = create_consolidated_v3_dataset(tmp_path / "dataset", n_episodes=4, n_frames_per_ep=8, fps=10)
    write_minimal_mp4(root / "videos/observation.images.front/chunk-000/file-000.mp4", n_frames=24, fps=10)
    result = check_videos(load_local(root))
    assert result.severity == Severity.FAIL
    msgs = [m.message for m in result.messages if m.severity == Severity.FAIL]
    assert any("episode(s) [3] end after that" in m for m in msgs)


def test_gap_between_episodes_in_shard_warns(tmp_path):
    """Moving a whole span (length still right) leaves a gap and an overlap with its neighbours."""
    from tests.conftest import create_consolidated_v3_dataset

    root = create_consolidated_v3_dataset(tmp_path / "dataset", n_episodes=4, n_frames_per_ep=8, fps=10)
    for col in ("from_timestamp", "to_timestamp"):
        _edit_episode_meta(root, f"videos/observation.images.front/{col}", lambda ep, v: v + 0.3 if ep == 1 else v)
    result = check_videos(load_local(root))
    warns = [m.message for m in result.messages if m.severity == Severity.WARN]
    assert any("episode 1 starts at" in m for m in warns)
    assert not any("doesn't match their length" in m for m in result.messages for m in [m.message])
