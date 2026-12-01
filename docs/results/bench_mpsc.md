# bench_mpsc

14 CPUs, 2026-11-30T10:20:21-06:00, benchmark library build: release. Raw data: [raw/bench_mpsc.json](raw/bench_mpsc.json).

**M items/s (higher is better)**

| series \ threads | 2 | 3 | 5 | 9 |
|---|---|---|---|---|
| `BM_MpscIntrusive` | 199 | 26.8 | 30.8 | 19.1 |
| `BM_MpscQueue` | 8.73 | 16.2 | 20.7 | 9.66 |
| `BM_MpmcQueue` | 146 | 155 | 17.4 | 4.77 |
| `BM_MutexQueue` | 62.6 | 31.0 | 18.6 | 8.72 |

![bench_mpsc: M items/s (higher is better)](bench_mpsc.png)
