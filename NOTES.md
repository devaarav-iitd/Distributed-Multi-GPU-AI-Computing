# Dev notes

- The trace's first 25 pods are spread over ~100 days, then arrivals get dense. Replay starts at pod 26.
- At target load 0.85 measured utilization was only ~43% (ramp-up + long jobs past the horizon), so every policy looked the same. Load factor 2.5 gives ~73%.
- First protocol version was *worse* than random probing (mean wait 593 s vs 363 s):
  1. Queue choice ignored running jobs, so jobs were sent to nodes busy for hours. Added `time_until_fit` (didn't help much alone).
  2. Per-node queues: nodes only served their own queue. Switched to pulling from any peer's queue.
  3. Oldest-first ordering was the real problem (central FIFO is also worse than random here). HRRN ordering brought mean wait to ~185 s.
- Utilization doesn't move (+0.7 pp). Below saturation it's set by demand; at saturation all policies cap around 78–80%. Throughput (jobs/h) is what improves.
- Recovery barely improves (-4%): detection is 10 s vs 60 s, but restarted jobs still wait in the queue.
- Wasted GPU-hours are higher for the protocol because jobs caught cheating get re-run.
