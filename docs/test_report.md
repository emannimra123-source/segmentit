# SegmentIt test report

Date: 2026-12-22  
Result: 15 of 15 tests passed

| # | Type | Test | Result |
|---|---|---|---|
| 1 | BadInput | A row with a missing column gives an error | PASS |
| 2 | BadInput | A file with only a header gives an error | PASS |
| 3 | BadInput | k = 0 and k larger than the row count give an error | PASS |
| 4 | BadInput | Missing file gives an error | PASS |
| 5 | BadInput | Text in a number column gives an error | PASS |
| 6 | Parallel | More processes than rows still works | PASS |
| 7 | Parallel | OpenMP and MPI labels match serial on 50,000 rows for all mixes | PASS |
| 8 | Unit | A column with one repeated value does not break normalization | PASS |
| 9 | Unit | k = number of rows gives every row its own group | PASS |
| 10 | Unit | k = 1 puts everyone in one group | PASS |
| 11 | Unit | 10 customers with known groups are split 3, 3, 4 by all engines | PASS |
| 12 | Website | Bad k, no features and bad files show an error message | PASS |
| 13 | Website | Elbow chart is created | PASS |
| 14 | Website | Upload, cluster, chart and CSV download work together | PASS |
| 15 | Website | Rows with missing values are skipped and reported | PASS |
