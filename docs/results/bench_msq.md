# bench_msq

14 CPUs, 2026-11-30T10:20:41-06:00, benchmark library build: release. Raw data: [raw/bench_msq.json](raw/bench_msq.json).

**M items/s (higher is better)**

| series \ threads | 2 | 4 | 8 | 16 |
|---|---|---|---|---|
| `BM_MsqHazard` | 12.7 | 6.94 | 3.20 | 2.02 |
| `BM_MsqEpoch` | 12.3 | 8.93 | 3.44 | 1.79 |
| `BM_Mpmc` | 40.1 | 10.4 | 4.82 | 3.05 |
| `BM_MpmcNoWindow` | 154 | 72.3 | 5.64 | 18.3 |
| `BM_MutexQueue` | 50.6 | 21.2 | 22.1 | 31.9 |

![bench_msq: M items/s (higher is better)](bench_msq.png)
