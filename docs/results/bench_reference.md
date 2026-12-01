# bench_reference

14 CPUs, 2026-11-30T10:20:51-06:00, benchmark library build: release. Raw data: [raw/bench_reference.json](raw/bench_reference.json).

**M items/s (higher is better)**

| series \ threads | 2 | 4 | 8 | 16 |
|---|---|---|---|---|
| `BM_Mpmc` | 153 | 80.7 | 4.81 | 16.2 |
| `BM_Moodycamel` | 26.9 | 17.3 | 8.22 | 9.43 |
| `BM_Mutex` | 16.9 | 24.6 | 29.3 | 34.6 |
| `BM_Spsc` | 483 |  |  |  |

![bench_reference: M items/s (higher is better)](bench_reference.png)
