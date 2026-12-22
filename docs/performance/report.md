# SegmentIt performance results

CPU: AMD EPYC 7763 64-Core Processor  
Physical cores: 1, logical CPUs: 2  
k = 10, median of 3 runs. File reading and writing are not included.

| Rows | Engine | Processes | Threads | Seconds | Speedup | Efficiency % |
|---|---|---|---|---|---|---|
| 50000 | Serial | 1 | 1 | 0.1315 | 1.00 | 100 |
| 50000 | OpenMP | 1 | 1 | 0.1158 | 1.14 | 114 |
| 50000 | OpenMP | 1 | 2 | 0.1097 | 1.20 | 60 |
| 50000 | OpenMP | 1 | 4 | 0.1265 | 1.04 | 26 |
| 50000 | OpenMP | 1 | 8 | 0.1204 | 1.09 | 14 |
| 50000 | MPI+OpenMP | 1 | 1 | 0.1166 | 1.13 | 113 |
| 50000 | MPI+OpenMP | 2 | 1 | 0.1076 | 1.22 | 61 |
| 50000 | MPI+OpenMP | 4 | 1 | 0.1179 | 1.11 | 28 |
| 50000 | MPI+OpenMP | 8 | 1 | 0.1332 | 0.99 | 12 |
| 100000 | Serial | 1 | 1 | 0.1982 | 1.00 | 100 |
| 100000 | OpenMP | 1 | 1 | 0.1833 | 1.08 | 108 |
| 100000 | OpenMP | 1 | 2 | 0.1766 | 1.12 | 56 |
| 100000 | OpenMP | 1 | 4 | 0.1946 | 1.02 | 25 |
| 100000 | OpenMP | 1 | 8 | 0.2029 | 0.98 | 12 |
| 100000 | MPI+OpenMP | 1 | 1 | 0.2104 | 0.94 | 94 |
| 100000 | MPI+OpenMP | 2 | 1 | 0.1682 | 1.18 | 59 |
| 100000 | MPI+OpenMP | 4 | 1 | 0.1995 | 0.99 | 25 |
| 100000 | MPI+OpenMP | 8 | 1 | 0.2452 | 0.81 | 10 |
| 200000 | Serial | 1 | 1 | 0.5758 | 1.00 | 100 |
| 200000 | OpenMP | 1 | 1 | 0.4710 | 1.22 | 122 |
| 200000 | OpenMP | 1 | 2 | 0.4623 | 1.25 | 62 |
| 200000 | OpenMP | 1 | 4 | 0.4756 | 1.21 | 30 |
| 200000 | OpenMP | 1 | 8 | 0.4499 | 1.28 | 16 |
| 200000 | MPI+OpenMP | 1 | 1 | 0.4334 | 1.33 | 133 |
| 200000 | MPI+OpenMP | 2 | 1 | 0.4159 | 1.38 | 69 |
| 200000 | MPI+OpenMP | 4 | 1 | 0.3787 | 1.52 | 38 |
| 200000 | MPI+OpenMP | 8 | 1 | 0.3729 | 1.54 | 19 |
| 200000 | MPI+OpenMP | 1 | 8 | 0.4143 | 1.39 | 17 |
| 200000 | MPI+OpenMP | 2 | 4 | 0.4169 | 1.38 | 17 |
| 200000 | MPI+OpenMP | 4 | 2 | 2.1421 | 0.27 | 3 |
