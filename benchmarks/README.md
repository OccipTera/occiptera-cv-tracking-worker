# Benchmarks

`run_benchmark.py` measures a tracking run (and optionally a re-anchor) end to end
on whatever stack it is pointed at. It is how the published performance numbers were taken.

1. Start the stack: Azurite (or an Azure storage account), Redis, the API with
   `AUTH_MODE=disabled`, and a tracking worker on the GPU under test
   (`WORKER_QUEUES=jobs-tracking,jobs-reanchor`). Add a media worker
   (`jobs-media`) if you want the automatic quality check to complete.
2. Export the same storage connection strings the API uses, then run:

   ```
   python benchmarks/run_benchmark.py --frames 1000 --objects 3 --width 1920 --height 1080 --reanchor-start 900
   ```

3. It prints one JSON line: wall time, output counts and the API's event-loop lag.
   Run it before and after a change on the same machine and compare. Keep the
   lines under `plan/benchmarks/` (git-ignored).

Tracking time depends on the GPU, the model and the clip, so only compare runs
made on the same hardware with the same arguments. Peak VRAM and host memory are
not recorded by the script; watch `nvidia-smi` or the container's memory meanwhile.

## API load (`api_load.py`)

Ten virtual users browse (job list, a job, logs, quality issues, catalog, annotations) and save annotations while two
simulated running jobs publish 20 log lines a second each to their Redis streams and three clients follow the live
streams. It needs no GPU.

    python benchmarks/api_load.py --url http://127.0.0.1:18000 --redis-port 6379 --users 10 --seconds 60

It prints per-endpoint p50/p95/p99/max, error counts, how many live events were published and received, and the API's
event-loop lag before and after. Targets: queries p95 under 100 ms, commands p95 under 300 ms, nothing over 1 s,
loop lag p99 under 20 ms. Run it against Azurite and a local Redis for repeatable numbers; against a real storage account
the command times will differ because every write is a network call.

