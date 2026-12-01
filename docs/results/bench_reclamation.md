# bench_reclamation

14 CPUs, 2026-11-30T10:20:31-06:00, benchmark library build: release. Raw data: [raw/bench_reclamation.json](raw/bench_reclamation.json).

**M items/s (higher is better)**

| series \ threads | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| `BM_ReadNone` | 978 | 1916 | 3408 | 6742 |
| `BM_ReadHazard` | 1302 | 2514 | 4182 | 7366 |
| `BM_ReadEpoch` | 414 | 804 | 1501 | 2406 |
| `BM_ReadChainHazard` | 251 | 541 | 959 | 1899 |
| `BM_ReadChainEpoch` | 218 | 448 | 769 | 1174 |
| `BM_UpdateDelete` | 71.9 | 15.8 | 17.8 | 14.1 |
| `BM_UpdateHazard` | 55.3 | 27.4 | 22.9 | 16.6 |
| `BM_UpdateEpoch` | 46.0 | 19.3 | 18.9 | 13.0 |

![bench_reclamation: M items/s (higher is better)](bench_reclamation.png)
