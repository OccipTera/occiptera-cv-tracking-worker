"""The review pictures of new runs are written at JPEG quality 85, unless the setting says otherwise."""

import re
from pathlib import Path

from tracking_worker.common import PREVIEW_JPEG_QUALITY

SOURCE = Path(__file__).resolve().parents[1] / "tracking_worker" / "multi_object_worker.py"


def test_the_default_preview_quality_is_85():
    assert PREVIEW_JPEG_QUALITY == 85


def test_the_worker_reads_the_setting_with_that_default_and_no_other_number():
    text = SOURCE.read_text(encoding="utf-8")
    assert 'env_int("SAM2_PREVIEW_JPEG_QUALITY", PREVIEW_JPEG_QUALITY, minimum=1)' in text
    assert not re.search(r"quality\s*=\s*\d+", text)  # no second default hidden in a signature
