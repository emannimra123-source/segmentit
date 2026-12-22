python3 data/make_data.py 1000000 data/big.csv
g++ -O2 -Wall engine/serial.cpp -o engine/serial
g++ -O2 -Wall -fopenmp engine/omp.cpp -o engine/omp
nproc
./engine/serial data/big.csv 5 data/s.csv | tail -3
for t in 1 2 4; do
  OMP_NUM_THREADS=$t ./engine/omp data/big.csv 5 data/o.csv | grep -E "Threads|Time"
  cmp data/s.csv data/o.csv && echo "SAME"
done