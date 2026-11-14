import threading
import time

import pytest

from gpu_tuning import WriterPool, autocast_dtype, offload_state, tf32_enabled

GIB = 1024**3


def test_precision_follows_the_gpu_generation():
    assert autocast_dtype((8, 6)) == "bf16"      # RTX 30xx
    assert autocast_dtype((12, 0)) == "bf16"     # RTX 50xx
    assert autocast_dtype((7, 5)) == "fp16"      # T4
    assert autocast_dtype(None) == "fp32"
    assert autocast_dtype((7, 5), "bf16") == "bf16"
    with pytest.raises(ValueError):
        autocast_dtype((8, 0), "half")


def test_tf32_only_on_ampere_and_newer():
    assert tf32_enabled((8, 6)) and tf32_enabled((9, 0))
    assert not tf32_enabled((7, 5)) and not tf32_enabled(None)


def test_auto_offload_keeps_state_on_the_gpu_only_when_it_fits():
    # 3 objects x 360 frames ~ 10.5 GiB of memory bank.
    assert offload_state("auto", 16 * GIB, 3, 360) is True
    assert offload_state("auto", 80 * GIB, 3, 360) is False
    assert offload_state("auto", 24 * GIB, 1, 240) is False
    assert offload_state("auto", None, 1, 10) is True     # unknown VRAM: safe
    assert offload_state("true", 80 * GIB, 1, 1) is True
    assert offload_state("false", 1 * GIB, 9, 999) is False


def test_the_writer_pool_runs_off_the_caller_thread_and_is_bounded():
    pool = WriterPool(threads=2, max_pending=2)
    seen: set[str] = set()
    gate = threading.Event()

    def work():
        gate.wait(2)
        seen.add(threading.current_thread().name)

    pool.submit(work)
    pool.submit(work)
    blocked = threading.Event()

    def third():
        pool.submit(lambda: None)
        blocked.set()

    thread = threading.Thread(target=third)
    thread.start()
    time.sleep(0.2)
    assert not blocked.is_set()          # full: the producer waits
    gate.set()
    thread.join(2)
    assert blocked.is_set()
    pool.close()
    assert seen and threading.current_thread().name not in seen


def test_a_failed_write_is_raised_when_draining():
    pool = WriterPool(threads=1)

    def boom():
        raise OSError("disk full")

    pool.submit(boom)
    with pytest.raises(OSError):
        pool.close()


def test_chunk_size_follows_the_gpu_and_never_exceeds_the_ram_budget():
    from gpu_tuning import boundary_prompt_mode, chunk_frames

    frame_1080p = 1920 * 1080 * 3
    budget = 4 * GIB
    assert chunk_frames(None, 16 * GIB, frame_1080p, budget) == 240
    assert chunk_frames(None, 24 * GIB, frame_1080p, budget) == 360 or chunk_frames(None, 24 * GIB, frame_1080p, budget) == budget // frame_1080p
    assert chunk_frames(None, 80 * GIB, frame_1080p, 64 * GIB) == 1000
    assert chunk_frames(500, 24 * GIB, frame_1080p, 64 * GIB) == 500        # explicit setting wins
    # 4K frames are four times as big: the budget cuts the chunk down.
    assert chunk_frames(None, 24 * GIB, 3840 * 2160 * 3, budget) == budget // (3840 * 2160 * 3) < 360
    assert chunk_frames(1000, None, 10**9, budget) == 8                      # never below a few frames
    assert boundary_prompt_mode("") == "mask" and boundary_prompt_mode("BOX") == "box"
    with pytest.raises(ValueError):
        boundary_prompt_mode("circle")
