# python3 data/make_data.py 1000000 data/big.csv
import sys
import numpy as np

n, path = int(sys.argv[1]), sys.argv[2]
rng = np.random.default_rng(42)
centers = np.array([[22, 25, 80], [30, 60, 60], [40, 90, 20], [50, 40, 40], [60, 75, 75]])
group = rng.integers(0, len(centers), n)
data = centers[group] + rng.normal(0, 10, (n, 3))
np.savetxt(path, data, fmt="%.2f", delimiter=",", header="age,income,spending", comments="")
print("Bani:", path, n, "rows")