# Benchmarks

`run_benchmark.py` measures a tracking run (and optionally a re-anchor) end to end
on whatever stack it is pointed at. It is how the plan 06 numbers were taken.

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
