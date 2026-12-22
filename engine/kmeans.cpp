// MPI + OpenMP K-means
// OMP_NUM_THREADS=2 mpirun -np 2 ./kmeans input.csv k output.csv
#include <mpi.h>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
using namespace std;

double dist2(const double* a, const double* b, int d) {
    double s = 0;
    for (int j = 0; j < d; j++) s += (a[j] - b[j]) * (a[j] - b[j]);
    return s;
}

// CSV parhna (sirf rank 0). Masla ho to error ka message wapas deta hai.
string readCsv(const char* path, string& header, vector<string>& rows,
               vector<double>& x, int& d) {
    ifstream in(path);
    if (!in) return "file nahi khuli";
    string line, cell;
    getline(in, header);
    if (!header.empty() && header.back() == '\r') header.pop_back();
    d = count(header.begin(), header.end(), ',') + 1;
    while (getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        stringstream ss(line);
        int c = 0;
        while (getline(ss, cell, ',')) {
            try { x.push_back(stod(cell)); c++; }
            catch (...) { return "number nahi hai: " + line; }
        }
        if (c != d) return "columns ghalat: " + line;
        rows.push_back(line);
    }
    return "";
}

int main(int argc, char** argv) {
    int provided, rank, size;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);   // mera number
    MPI_Comm_size(MPI_COMM_WORLD, &size);   // kul processes

    // 1. Rank 0 file parhta aur check karta hai
    int info[3] = {0, 0, 0};                // n, d, k   (n = 0 matlab error)
    string header;
    vector<string> rows;
    vector<double> x, cen;
    if (rank == 0) {
        string err;
        if (argc != 4) err = "Usage: kmeans input.csv k output.csv";
        else err = readCsv(argv[1], header, rows, x, info[1]);
        int n = rows.size();
        if (err.empty()) {
            info[2] = atoi(argv[2]);
            if (info[2] < 1 || info[2] > n) err = "k 1 se " + to_string(n) + " tak ho";
        }
        if (err.empty()) info[0] = n;
        else cerr << "Error: " << err << "\n";
    }
    MPI_Bcast(info, 3, MPI_INT, 0, MPI_COMM_WORLD);
    int n = info[0], d = info[1], k = info[2];
    if (n == 0) { MPI_Finalize(); return 1; }

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    // 2. Rank 0: normalize aur shuru ke centroids
    cen.resize(k * d);
    if (rank == 0) {
        for (int j = 0; j < d; j++) {
            double lo = x[j], hi = x[j];
            for (int i = 0; i < n; i++) {
                lo = min(lo, x[i * d + j]);
                hi = max(hi, x[i * d + j]);
            }
            for (int i = 0; i < n; i++)
                x[i * d + j] = hi > lo ? (x[i * d + j] - lo) / (hi - lo) : 0;
        }
        copy(x.begin(), x.begin() + d, cen.begin());
        vector<double> nearest(n, INFINITY);
        for (int c = 1; c < k; c++) {
            int far = 0;
            for (int i = 0; i < n; i++) {
                nearest[i] = min(nearest[i], dist2(&x[i * d], &cen[(c - 1) * d], d));
                if (nearest[i] > nearest[far]) far = i;
            }
            for (int j = 0; j < d; j++) cen[c * d + j] = x[far * d + j];
        }
    }

    // 3. Har process ka hissa: n / size, bachi hui rows pehle walon ko
    vector<int> rowCnt(size), rowOff(size), valCnt(size), valOff(size);
    for (int p = 0, off = 0; p < size; p++) {
        rowCnt[p] = n / size + (p < n % size ? 1 : 0);
        rowOff[p] = off;
        off += rowCnt[p];
        valCnt[p] = rowCnt[p] * d;
        valOff[p] = rowOff[p] * d;
    }
    int m = rowCnt[rank];                   // meri rows
    vector<double> mine(m * d);
    MPI_Scatterv(x.data(), valCnt.data(), valOff.data(), MPI_DOUBLE,
                 mine.data(), m * d, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(cen.data(), k * d, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // 4. K-means loop
    vector<int> label(m, -1), cnt(k);
    vector<double> sum(k * d);
    double error = 0;
    int iter = 0;
    while (iter < 100) {
        iter++;
        fill(sum.begin(), sum.end(), 0.0);
        fill(cnt.begin(), cnt.end(), 0);
        error = 0;
        int changed = 0;
        double* S = sum.data();
        int* C = cnt.data();

        // 4a. Apni rows ko threads mein baant kar assign karna
        #pragma omp parallel for schedule(static) \
            reduction(+ : S[:k * d], C[:k], error, changed)
        for (int i = 0; i < m; i++) {
            int best = 0;
            double bestD = INFINITY;
            for (int c = 0; c < k; c++) {
                double t = dist2(&mine[i * d], &cen[c * d], d);
                if (t < bestD) { bestD = t; best = c; }
            }
            if (label[i] != best) { label[i] = best; changed++; }
            C[best]++;
            error += bestD;
            for (int j = 0; j < d; j++) S[best * d + j] += mine[i * d + j];
        }

        // 4b. Sab processes ke totals jama, natija sab ke paas
        MPI_Allreduce(MPI_IN_PLACE, S, k * d, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, C, k, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &changed, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        if (changed == 0) break;

        // 4c. Naya centroid = group ka average
        for (int c = 0; c < k; c++)
            if (cnt[c] > 0)
                for (int j = 0; j < d; j++) cen[c * d + j] = sum[c * d + j] / cnt[c];
    }

    // 5. Sab labels rank 0 par wapas
    vector<int> all(rank == 0 ? n : 0);
    MPI_Gatherv(label.data(), m, MPI_INT, all.data(), rowCnt.data(), rowOff.data(),
                MPI_INT, 0, MPI_COMM_WORLD);
    double sec = MPI_Wtime() - start;

    // 6. Rank 0 result save karta hai
    int ok = 1;
    if (rank == 0) {
        ofstream out(argv[3]);
        if (!out) { cerr << "Error: output file nahi bani\n"; ok = 0; }
        else {
            out << header << ",cluster\n";
            for (int i = 0; i < n; i++) out << rows[i] << "," << all[i] << "\n";
            cout << "Processes: " << size << ", Threads: " << omp_get_max_threads() << "\n";
            cout << "Customers: " << n << ", Features: " << d << ", k: " << k << "\n";
            for (int c = 0; c < k; c++) cout << "Group " << c << ": " << cnt[c] << " customers\n";
            cout << "Iterations: " << iter << "\nError: " << error << "\nTime: " << sec << " sec\n";
        }
    }
    MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return ok ? 0 : 1;
}