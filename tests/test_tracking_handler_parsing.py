"""The tracking handler derives progress from the model's own output lines."""

from tracking_worker.handlers.tracking import _FRAME_LINE, _VIDEO_LINE


def test_video_total_and_frame_lines_are_recognised():
    assert _VIDEO_LINE.search("Video: 900 frames, 640x360 at 30 FPS").group(1) == "900"
    assert _FRAME_LINE.search("Frame 719: 0 objects").group(1) == "719"
    # A progress-bar fragment glued to a frame line (as the model prints it).
    assert _FRAME_LINE.search("frame loading (JPEG):  41%|████| 37/90 [..]Frame 2: 1 objects").group(1) == "2"


def test_progress_bars_do_not_look_like_frames():
    assert _FRAME_LINE.search("propagate in video:   3%|▎         | 3/90 [00:00<00:03, 27.76it/s]") is None
    assert _VIDEO_LINE.search("Found 900 frames") is None
