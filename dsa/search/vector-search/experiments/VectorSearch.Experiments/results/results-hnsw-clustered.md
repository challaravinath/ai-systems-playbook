# HNSW on Clustered (generated, seed 1): recall@10, work and time vs efSearch

Run 2026-12-11 00:20. Machine: Intel Core Ultra 5 225U, 14 logical processors (class 1: 4 logical processors, class 0: 10 logical processors), Microsoft Windows 10.0.26300, .NET 10.0.12, Vector<float>.Count = 8.
Data: Generated: 1,000 Gaussian clusters in 128 dimensions, Zipf sizes 1/(rank + 1) (largest 133,914, smallest 109 base vectors), spread 1.5; 95.3 % of each query's true 10 nearest come from its own cluster. A model, not real embeddings. Base 1,000,000 x 128, learn 100,000, queries 10,000; answer key: exact search, computed when the data was generated. Squared L2, k = 10. Heuristic neighbour selection, Mmax0 = 2M, mL = 1/ln M, seed 1, built single-threaded on the same pinned core as the searches.
Time: each search first warmed up unpinned until two 250 ms batches agree within 5 % and the JIT compiles nothing new; then the first 1,000 queries, one at a time, one thread pinned to a fastest-class core at high priority, 50 warm-up queries, each query timed on its own; medians over 3 repeats, alternating which search goes first; spread = (max - min) / median of the mean, above 10 % marked *. Mean, p50, p95, p99 are medians over the repeats. Each build setting ran in its own fresh process.

**Exact search:** 22.321 ms per query = 22.3 ns per distance (straight scan).

## M = 8, efConstruction = 100

Build: 261.1 s (4.4 min). Index memory (managed heap added by the build): 88.3 MB, of which layer-0 array 64.8 MB (computed) and one search thread's visited array 3.8 MB; each further searching thread adds 3.8 MB. Base vectors 488.3 MB. Process peak working set 598 MB. Top layer 6; layer-0 links per node 8.30 (limit 16).

| efSearch | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | ns/distance (exact: 22.3) |
|---|---|---|---|---|---|---|---|
| 10 | 0.0780 | 269 | 0.044 (58 % *) | 0.042 | 0.063 | 0.084 | 165.2 |
| 16 | 0.1074 | 366 | 0.064 (35 % *) | 0.060 | 0.093 | 0.115 | 173.4 |
| 32 | 0.1677 | 600 | 0.111 (23 % *) | 0.103 | 0.164 | 0.207 | 185.4 |
| 64 | 0.2501 | 1016 | 0.193 (3 %) | 0.179 | 0.282 | 0.364 | 189.8 |
| 128 | 0.3621 | 1764 | 0.355 (2 %) | 0.330 | 0.526 | 0.639 | 201.0 |
| 256 | 0.4839 | 3035 | 0.647 (0 %) | 0.603 | 0.965 | 1.239 | 213.2 |
| 512 | 0.5901 | 5061 | 1.169 (1 %) | 1.136 | 1.680 | 1.958 | 230.9 |

## M = 8, efConstruction = 200

Build: 489.0 s (8.2 min). Index memory (managed heap added by the build): 88.3 MB, of which layer-0 array 64.8 MB (computed) and one search thread's visited array 3.8 MB; each further searching thread adds 3.8 MB. Base vectors 488.3 MB. Process peak working set 598 MB. Top layer 6; layer-0 links per node 9.80 (limit 16).

| efSearch | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | ns/distance (exact: 22.3) |
|---|---|---|---|---|---|---|---|
| 10 | 0.0834 | 272 | 0.044 (45 % *) | 0.040 | 0.066 | 0.113 | 163.5 |
| 16 | 0.1185 | 372 | 0.066 (34 % *) | 0.061 | 0.092 | 0.132 | 177.2 |
| 32 | 0.1868 | 611 | 0.112 (12 % *) | 0.104 | 0.162 | 0.215 | 182.6 |
| 64 | 0.2844 | 1040 | 0.197 (8 %) | 0.180 | 0.293 | 0.396 | 189.5 |
| 128 | 0.4179 | 1808 | 0.362 (0 %) | 0.331 | 0.549 | 0.694 | 200.2 |
| 256 | 0.5658 | 3100 | 0.653 (1 %) | 0.611 | 0.985 | 1.228 | 210.5 |
| 512 | 0.7013 | 5149 | 1.187 (1 %) | 1.149 | 1.750 | 2.022 | 230.5 |

## M = 16, efConstruction = 100

Build: 390.4 s (6.5 min). Index memory (managed heap added by the build): 147.1 MB, of which layer-0 array 125.9 MB (computed) and one search thread's visited array 3.8 MB; each further searching thread adds 3.8 MB. Base vectors 488.3 MB. Process peak working set 660 MB. Top layer 4; layer-0 links per node 16.50 (limit 32).

| efSearch | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | ns/distance (exact: 22.3) |
|---|---|---|---|---|---|---|---|
| 10 | 0.1926 | 493 | 0.078 (13 % *) | 0.073 | 0.114 | 0.144 | 158.9 |
| 16 | 0.2567 | 672 | 0.113 (5 %) | 0.106 | 0.162 | 0.210 | 168.1 |
| 32 | 0.3759 | 1085 | 0.190 (2 %) | 0.179 | 0.274 | 0.346 | 174.9 |
| 64 | 0.5112 | 1789 | 0.319 (6 %) | 0.302 | 0.468 | 0.611 | 178.2 |
| 128 | 0.6573 | 2987 | 0.555 (2 %) | 0.544 | 0.809 | 0.999 | 186.0 |
| 256 | 0.7779 | 4914 | 0.940 (2 %) | 0.948 | 1.347 | 1.723 | 191.3 |
| 512 | 0.8565 | 8059 | 1.603 (1 %) | 1.636 | 2.211 | 2.596 | 198.9 |

## M = 16, efConstruction = 200

Build: 693.0 s (11.6 min). Index memory (managed heap added by the build): 147.1 MB, of which layer-0 array 125.9 MB (computed) and one search thread's visited array 3.8 MB; each further searching thread adds 3.8 MB. Base vectors 488.3 MB. Process peak working set 653 MB. Top layer 4; layer-0 links per node 19.73 (limit 32).

| efSearch | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | ns/distance (exact: 22.3) |
|---|---|---|---|---|---|---|---|
| 10 | 0.2122 | 504 | 0.072 (17 % *) | 0.067 | 0.113 | 0.150 | 143.6 |
| 16 | 0.2863 | 687 | 0.114 (27 % *) | 0.106 | 0.158 | 0.209 | 165.5 |
| 32 | 0.4194 | 1112 | 0.195 (5 %) | 0.183 | 0.288 | 0.349 | 175.4 |
| 64 | 0.5703 | 1832 | 0.329 (2 %) | 0.316 | 0.473 | 0.606 | 179.8 |
| 128 | 0.7246 | 3054 | 0.563 (1 %) | 0.549 | 0.833 | 1.037 | 184.5 |
| 256 | 0.8488 | 5050 | 0.963 (0 %) | 0.962 | 1.413 | 1.825 | 190.8 |
| 512 | 0.9211 | 8339 | 1.639 (1 %) | 1.667 | 2.264 | 2.769 | 196.6 |

## M = 32, efConstruction = 100

Build: 585.6 s (9.8 min). Index memory (managed heap added by the build): 268.1 MB, of which layer-0 array 248.0 MB (computed) and one search thread's visited array 3.8 MB; each further searching thread adds 3.8 MB. Base vectors 488.3 MB. Process peak working set 774 MB. Top layer 3; layer-0 links per node 26.17 (limit 64).

| efSearch | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | ns/distance (exact: 22.3) |
|---|---|---|---|---|---|---|---|
| 10 | 0.3527 | 851 | 0.137 (3 %) | 0.130 | 0.205 | 0.263 | 160.6 |
| 16 | 0.4588 | 1143 | 0.187 (4 %) | 0.177 | 0.282 | 0.389 | 163.5 |
| 32 | 0.6258 | 1784 | 0.300 (3 %) | 0.293 | 0.439 | 0.546 | 168.3 |
| 64 | 0.7707 | 2813 | 0.485 (1 %) | 0.493 | 0.696 | 0.903 | 172.5 |
| 128 | 0.8772 | 4504 | 0.795 (2 %) | 0.810 | 1.129 | 1.512 | 176.6 |
| 256 | 0.9379 | 7351 | 1.342 (1 %) | 1.361 | 1.867 | 2.251 | 182.6 |
| 512 | 0.9664 | 12395 | 2.310 (1 %) | 2.364 | 3.287 | 3.748 | 186.4 |

## M = 32, efConstruction = 200

Build: 1100.8 s (18.3 min). Index memory (managed heap added by the build): 268.1 MB, of which layer-0 array 248.0 MB (computed) and one search thread's visited array 3.8 MB; each further searching thread adds 3.8 MB. Base vectors 488.3 MB. Process peak working set 774 MB. Top layer 3; layer-0 links per node 32.95 (limit 64).

| efSearch | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | ns/distance (exact: 22.3) |
|---|---|---|---|---|---|---|---|
| 10 | 0.3968 | 898 | 0.121 (7 %) | 0.116 | 0.178 | 0.216 | 135.0 |
| 16 | 0.5068 | 1197 | 0.158 (5 %) | 0.150 | 0.230 | 0.295 | 131.6 |
| 32 | 0.6739 | 1874 | 0.283 (8 %) | 0.267 | 0.416 | 0.509 | 151.0 |
| 64 | 0.8123 | 2982 | 0.511 (1 %) | 0.509 | 0.704 | 0.949 | 171.3 |
| 128 | 0.9087 | 4864 | 0.853 (1 %) | 0.863 | 1.153 | 1.579 | 175.4 |
| 256 | 0.9590 | 8122 | 1.456 (10 %) | 1.470 | 1.974 | 2.300 | 179.3 |
| 512 | 0.9816 | 13952 | 2.570 (0 %) | 2.593 | 3.572 | 4.022 | 184.2 |

Total run time 65.2 min.
