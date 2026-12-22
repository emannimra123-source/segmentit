// OpenMP K-means: OMP_NUM_THREADS=4 ./omp input.csv k output.csv
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <sstream>
#include <string>
#include <vector>
using namespace std;

// Do points ke darmiyan faasla (square)
double dist2(const double* a, const double* b, int d) {
    double s = 0;
    for (int j = 0; j < d; j++) s += (a[j] - b[j]) * (a[j] - b[j]);
    return s;
}

int main(int argc, char** argv) {
    if (argc != 4) {
        cerr << "Usage: ./omp input.csv k output.csv\n";
        return 1;
    }
    int k = atoi(argv[2]);

    // 1. CSV parhna
    ifstream in(argv[1]);
    if (!in) { cerr << "Error: file nahi khuli\n"; return 1; }
    string header, line, cell;
    getline(in, header);
    if (!header.empty() && header.back() == '\r') header.pop_back();
    int d = count(header.begin(), header.end(), ',') + 1;  // columns
    vector<double> x;       // saara data ek lambi list mein
    vector<string> rows;    // asli rows, output ke liye
    while (getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        stringstream ss(line);
        int c = 0;
        while (getline(ss, cell, ',')) {
            try { x.push_back(stod(cell)); c++; }
            catch (...) { cerr << "Error: number nahi hai: " << line << "\n"; return 1; }
        }
        if (c != d) { cerr << "Error: columns ghalat: " << line << "\n"; return 1; }
        rows.push_back(line);
    }
    int n = rows.size();    // customers
    if (k < 1 || k > n) { cerr << "Error: k 1 se " << n << " tak ho\n"; return 1; }

    auto start = chrono::steady_clock::now();

    // 2. Normalize: har column ko 0 se 1 ke darmiyan lana
    for (int j = 0; j < d; j++) {
        double lo = x[j], hi = x[j];
        for (int i = 0; i < n; i++) {
            lo = min(lo, x[i * d + j]);
            hi = max(hi, x[i * d + j]);
        }
        for (int i = 0; i < n; i++)
            x[i * d + j] = hi > lo ? (x[i * d + j] - lo) / (hi - lo) : 0;
    }

    // 3. Shuru ke centroids: pehla customer, phir har dafa sab se door wala
    vector<double> cen(x.begin(), x.begin() + d);
    vector<double> nearest(n, INFINITY);
    while ((int)cen.size() < k * d) {
        const double* last = &cen[cen.size() - d];
        int far = 0;
        for (int i = 0; i < n; i++) {
            nearest[i] = min(nearest[i], dist2(&x[i * d], last, d));
            if (nearest[i] > nearest[far]) far = i;
        }
        for (int j = 0; j < d; j++) cen.push_back(x[far * d + j]);
    }

    // 4. K-means loop
    vector<int> label(n, -1), cnt(k);
    double error = 0;
    int iter = 0;
    while (iter < 100) {
        iter++;
        vector<double> sum(k * d, 0.0);
        fill(cnt.begin(), cnt.end(), 0);
        error = 0;
        int changed = 0;

        // 4a. Har customer ko qareeb tareen centroid dena (PARALLEL)
        // reduction: har thread ki apni sum/cnt copy, aakhir mein sab jama
        double* S = sum.data();
        int* C = cnt.data();
        #pragma omp parallel for schedule(static) \
            reduction(+ : S[:k * d], C[:k], error, changed)
        for (int i = 0; i < n; i++) {
            int best = 0;
            double bestD = INFINITY;
            for (int c = 0; c < k; c++) {
                double t = dist2(&x[i * d], &cen[c * d], d);
                if (t < bestD) { bestD = t; best = c; }
            }
            if (label[i] != best) { label[i] = best; changed++; }
            C[best]++;
            error += bestD;
            for (int j = 0; j < d; j++) S[best * d + j] += x[i * d + j];
        }
        if (changed == 0) break;   // koi group nahi badla, kaam khatam

        // 4b. Naya centroid = group ka average
        for (int c = 0; c < k; c++)
            if (cnt[c] > 0)
                for (int j = 0; j < d; j++) cen[c * d + j] = sum[c * d + j] / cnt[c];
    }

    double sec = chrono::duration<double>(chrono::steady_clock::now() - start).count();

    // 5. Result save karna
    ofstream out(argv[3]);
    if (!out) { cerr << "Error: output file nahi bani\n"; return 1; }
    out << header << ",cluster\n";
    for (int i = 0; i < n; i++) out << rows[i] << "," << label[i] << "\n";

    cout << "Threads: " << omp_get_max_threads() << "\n";
    cout << "Customers: " << n << ", Features: " << d << ", k: " << k << "\n";
    for (int c = 0; c < k; c++) cout << "Group " << c << ": " << cnt[c] << " customers\n";
    cout << "Iterations: " << iter << "\nError: " << error << "\nTime: " << sec << " sec\n";
}