# bench_spsc

14 CPUs, 2026-11-30T10:20:14-06:00, benchmark library build: release. Raw data: [raw/bench_spsc.json](raw/bench_spsc.json).

**M items/s (higher is better)**

| series \ argument | 64 | 1024 | 65536 |
|---|---|---|---|
| `BM_SpscRingBuffer` | 319 | 394 | 27.1 |
| `BM_MutexQueue` | 6.76 | 51.6 | 75.8 |

![bench_spsc: M items/s (higher is better)](bench_spsc.png)

**ns per iteration (lower is better)**

| series \ argument | - |
|---|---|
| `BM_SpscRoundTrip` | 138 |
| `BM_MutexRoundTrip` | 2566 |

![bench_spsc: ns per iteration (lower is better)](bench_spsc-time.png)
