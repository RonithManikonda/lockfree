# bench_locks

14 CPUs, 2026-11-30T10:20:45-06:00, benchmark library build: release. Raw data: [raw/bench_locks.json](raw/bench_locks.json).

**M items/s (higher is better)**

| series \ threads | 1 | 2 | 4 | 8 | 14 | 28 |
|---|---|---|---|---|---|---|
| `BM_StdMutex` | 195 | 150 | 44.3 | 72.6 | 93.2 | 107 |
| `BM_Tas` | 333 | 298 | 146 | 17.8 | 33.5 | 136 |
| `BM_Ticket` | 333 | 16.2 | 11.6 | 4.21 | 2.70 | 0.02 |
| `BM_Mcs` | 300 | 8.22 | 7.78 | 3.50 | 0.59 | 0.09 |

![bench_locks: M items/s (higher is better)](bench_locks.png)
