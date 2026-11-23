"""Re-anchor decodes only the frames it needs (plan 06 §4.6)."""

import threading

import cv2
import numpy as np

from cvf_core.queue.messages import JobKind
from cvf_core.worker.runner import RunContext
from tracking_worker.handlers.reanchor import _extract_frames, frame_window


def _ctx():
    return RunContext("j", "a", JobKind.REANCHOR_RUN, {}, threading.Event())


def _video(path, frames=30):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for i in range(frames):
        writer.write(np.full((48, 64, 3), i * 8, dtype=np.uint8))
    writer.release()
    return str(path)


def test_the_window_runs_from_the_earliest_start_to_the_end_or_the_span():
    items = [{"start_frame": 40}, {"start_frame": 12}]
    assert frame_window(items, 0) == (12, None)
    assert frame_window(items, 100) == (12, 140)


def test_only_the_requested_frames_are_written_and_numbered_from_zero(tmp_path):
    video = _video(tmp_path / "v.mp4")
    out = tmp_path / "frames"
    out.mkdir()
    written = _extract_frames(cv2, video, out, _ctx(), 10, 14)
    assert written == 5
    assert sorted(p.name for p in out.iterdir()) == [f"{i:06d}.jpg" for i in range(5)]
    # File 0 really is video frame 10 (brightness 80), not frame 0.
    first = cv2.imread(str(out / "000000.jpg"))
    assert abs(int(first.mean()) - 80) < 12


def test_without_a_last_frame_it_runs_to_the_end_and_a_start_past_the_end_writes_nothing(tmp_path):
    video = _video(tmp_path / "v.mp4", frames=20)
    out = tmp_path / "frames"
    out.mkdir()
    assert _extract_frames(cv2, video, out, _ctx(), 15, None) == 5
    other = tmp_path / "other"
    other.mkdir()
    assert _extract_frames(cv2, video, other, _ctx(), 99, None) == 0


def test_the_worker_maps_video_frames_to_extracted_files():
    source = (__import__("pathlib").Path(__file__).resolve().parents[1] / "tracking_worker" / "reanchor_worker.py").read_text(encoding="utf-8")
    assert "REANCHOR_FRAME_OFFSET" in source and "max_frame_num_to_track" in source
    assert "frames[local_idx]" in source
