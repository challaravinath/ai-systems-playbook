# HNSW on SIFT: recall@10, work and time vs efSearch

Run 2026-12-09 17:24. Machine: Intel Core Ultra 5 225U, 14 logical processors (class 1: 4 logical processors, class 0: 10 logical processors), Microsoft Windows 10.0.26300, .NET 10.0.12, Vector<float>.Count = 8.
Data: SIFT1M (TEXMEX, CC0), first 1,000,000 base vectors x 128 (shipped ground truth), queries 10,000. Squared L2, k = 10. Heuristic neighbour selection, Mmax0 = 2M, mL = 1/ln M, seed 1, built single-threaded on the same pinned core as the searches.
Time: first 1,000 queries, one at a time, pinned, 50 warm-up, each query timed on its own; mean, p50, p95, p99 are medians over 3 repeats; spread = (max - min) / median of the mean, above 10 % marked *. Each build setting ran in its own fresh process.

**Exact search:** 24.727 ms per query = 24.7 ns per distance (straight scan).

## M = 8, efConstruction = 100

Build: 202.2 s (3.4 min). Index memory (managed heap added by the build): 88.3 MB, of which layer-0 array 64.8 MB (computed) and one search thread's visited array 3.8 MB; each further searching thread adds 3.8 MB. Base vectors 488.3 MB. Process peak working set 630 MB. Top layer 6; layer-0 links per node 11.49 (limit 16).

| efSearch | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | ns/distance (exact: 24.7) |
|---|---|---|---|---|---|---|---|
| 10 | 0.5542 | 232 | 0.045 (20 % *) | 0.042 | 0.065 | 0.080 | 192.3 |
| 16 | 0.6539 | 296 | 0.065 (15 % *) | 0.058 | 0.089 | 0.143 | 219.2 |
| 32 | 0.7845 | 448 | 0.098 (17 % *) | 0.088 | 0.123 | 0.281 | 218.4 |
| 64 | 0.8815 | 724 | 0.158 (2 %) | 0.152 | 0.188 | 0.222 | 218.5 |
| 128 | 0.9434 | 1244 | 0.289 (2 %) | 0.280 | 0.336 | 0.960 | 232.2 |
| 256 | 0.9761 | 2203 | 0.519 (5 %) | 0.519 | 0.639 | 0.949 | 235.4 |
| 512 | 0.9890 | 3925 | 0.944 (3 %) | 0.951 | 1.149 | 1.830 | 240.5 |

## M = 8, efConstruction = 200

Build: 380.6 s (6.3 min). Index memory (managed heap added by the build): 88.3 MB, of which layer-0 array 64.8 MB (computed) and one search thread's visited array 3.8 MB; each further searching thread adds 3.8 MB. Base vectors 488.3 MB. Process peak working set 631 MB. Top layer 6; layer-0 links per node 11.78 (limit 16).

| efSearch | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | ns/distance (exact: 24.7) |
|---|---|---|---|---|---|---|---|
| 10 | 0.5589 | 234 | 0.045 (6 %) | 0.041 | 0.062 | 0.097 | 190.4 |
| 16 | 0.6610 | 299 | 0.064 (15 % *) | 0.054 | 0.086 | 0.164 | 215.2 |
| 32 | 0.7909 | 452 | 0.090 (27 % *) | 0.083 | 0.120 | 0.177 | 198.4 |
| 64 | 0.8894 | 733 | 0.155 (22 % *) | 0.148 | 0.200 | 0.575 | 211.7 |
| 128 | 0.9502 | 1262 | 0.279 (3 %) | 0.262 | 0.364 | 1.003 | 221.1 |
| 256 | 0.9790 | 2235 | 0.520 (3 %) | 0.510 | 0.667 | 1.364 | 232.5 |
| 512 | 0.9906 | 3987 | 0.981 (4 %) | 0.959 | 1.278 | 2.262 | 246.1 |

## M = 16, efConstruction = 100

Build: 273.2 s (4.6 min). Index memory (managed heap added by the build): 147.1 MB, of which layer-0 array 125.9 MB (computed) and one search thread's visited array 3.8 MB; each further searching thread adds 3.8 MB. Base vectors 488.3 MB. Process peak working set 687 MB. Top layer 4; layer-0 links per node 18.81 (limit 32).

| efSearch | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | ns/distance (exact: 24.7) |
|---|---|---|---|---|---|---|---|
| 10 | 0.6873 | 350 | 0.053 (9 %) | 0.050 | 0.073 | 0.092 | 151.7 |
| 16 | 0.7810 | 449 | 0.073 (14 % *) | 0.067 | 0.096 | 0.116 | 162.7 |
| 32 | 0.8865 | 689 | 0.114 (12 % *) | 0.109 | 0.142 | 0.175 | 165.5 |
| 64 | 0.9519 | 1138 | 0.191 (16 % *) | 0.193 | 0.231 | 0.268 | 167.7 |
| 128 | 0.9821 | 1967 | 0.348 (2 %) | 0.349 | 0.418 | 0.568 | 176.7 |
| 256 | 0.9934 | 3445 | 0.659 (7 %) | 0.655 | 0.841 | 1.522 | 191.4 |
| 512 | 0.9969 | 6020 | 1.212 (14 % *) | 1.238 | 1.756 | 2.135 | 201.2 |

## M = 16, efConstruction = 200

Build: 556.2 s (9.3 min). Index memory (managed heap added by the build): 147.1 MB, of which layer-0 array 125.9 MB (computed) and one search thread's visited array 3.8 MB; each further searching thread adds 3.8 MB. Base vectors 488.3 MB. Process peak working set 686 MB. Top layer 4; layer-0 links per node 20.74 (limit 32).

| efSearch | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | ns/distance (exact: 24.7) |
|---|---|---|---|---|---|---|---|
| 10 | 0.7018 | 367 | 0.062 (5 %) | 0.058 | 0.088 | 0.108 | 170.3 |
| 16 | 0.7949 | 472 | 0.091 (11 % *) | 0.078 | 0.114 | 0.153 | 192.8 |
| 32 | 0.8983 | 728 | 0.145 (10 %) | 0.130 | 0.171 | 0.241 | 200.0 |
| 64 | 0.9601 | 1209 | 0.235 (3 %) | 0.231 | 0.278 | 0.837 | 194.3 |
| 128 | 0.9868 | 2096 | 0.423 (9 %) | 0.396 | 0.502 | 1.179 | 202.1 |
| 256 | 0.9956 | 3676 | 0.779 (9 %) | 0.767 | 0.999 | 1.739 | 211.8 |
| 512 | 0.9977 | 6426 | 1.484 (22 % *) | 1.442 | 2.292 | 3.049 | 230.9 |

## M = 32, efConstruction = 100

Build: 331.8 s (5.5 min). Index memory (managed heap added by the build): 268.1 MB, of which layer-0 array 248.0 MB (computed) and one search thread's visited array 3.8 MB; each further searching thread adds 3.8 MB. Base vectors 488.3 MB. Process peak working set 808 MB. Top layer 3; layer-0 links per node 23.58 (limit 64).

| efSearch | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | ns/distance (exact: 24.7) |
|---|---|---|---|---|---|---|---|
| 10 | 0.7421 | 441 | 0.066 (10 % *) | 0.062 | 0.103 | 0.148 | 148.5 |
| 16 | 0.8271 | 567 | 0.088 (33 % *) | 0.082 | 0.131 | 0.227 | 155.6 |
| 32 | 0.9190 | 876 | 0.128 (10 %) | 0.128 | 0.168 | 0.235 | 145.7 |
| 64 | 0.9687 | 1451 | 0.280 (10 %) | 0.270 | 0.375 | 1.004 | 193.2 |
| 128 | 0.9894 | 2494 | 0.506 (29 % *) | 0.499 | 0.696 | 1.335 | 202.9 |
| 256 | 0.9964 | 4318 | 1.046 (17 % *) | 0.914 | 1.919 | 2.866 | 242.3 |
| 512 | 0.9979 | 7433 | 1.435 (7 %) | 1.463 | 2.109 | 2.534 | 193.1 |

## M = 32, efConstruction = 200

Build: 692.6 s (11.5 min). Index memory (managed heap added by the build): 268.1 MB, of which layer-0 array 248.0 MB (computed) and one search thread's visited array 3.8 MB; each further searching thread adds 3.8 MB. Base vectors 488.3 MB. Process peak working set 808 MB. Top layer 3; layer-0 links per node 28.94 (limit 64).

| efSearch | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | ns/distance (exact: 24.7) |
|---|---|---|---|---|---|---|---|
| 10 | 0.7734 | 496 | 0.092 (11 % *) | 0.083 | 0.122 | 0.156 | 185.0 |
| 16 | 0.8556 | 642 | 0.122 (18 % *) | 0.110 | 0.159 | 0.286 | 189.8 |
| 32 | 0.9394 | 1004 | 0.187 (8 %) | 0.174 | 0.234 | 0.289 | 186.1 |
| 64 | 0.9795 | 1680 | 0.299 (9 %) | 0.300 | 0.390 | 0.448 | 178.1 |
| 128 | 0.9944 | 2899 | 0.556 (9 %) | 0.560 | 0.723 | 1.112 | 191.7 |
| 256 | 0.9978 | 5016 | 1.026 (4 %) | 1.057 | 1.317 | 1.955 | 204.6 |
| 512 | 0.9985 | 8601 | 1.816 (0 %) | 1.872 | 2.370 | 2.837 | 211.1 |

Total run time 45.8 min.
