# HNSW on Clustered (generated, seed 1): recall@10, work and time vs efSearch

Run 2026-12-10 13:45. Machine: Intel Core Ultra 5 225U, 14 logical processors (class 1: 4 logical processors, class 0: 10 logical processors), Microsoft Windows 10.0.26300, .NET 10.0.12, Vector<float>.Count = 8.
Data: Generated: 1,000 Gaussian clusters in 128 dimensions, Zipf sizes 1/(rank + 1) (largest 133,914, smallest 109 base vectors), spread 1.5; 95.3 % of each query's true 10 nearest come from its own cluster. A model, not real embeddings. Base 1,000,000 x 128, learn 100,000, queries 10,000; answer key: exact search, computed when the data was generated. Squared L2, k = 10. Heuristic neighbour selection, Mmax0 = 2M, mL = 1/ln M, seed 1, built single-threaded on the same pinned core as the searches.
Time: each search first warmed up unpinned until two 250 ms batches agree within 5 % and the JIT compiles nothing new; then the first 1,000 queries, one at a time, one thread pinned to a fastest-class core at high priority, 50 warm-up queries, each query timed on its own; medians over 3 repeats, alternating which search goes first; spread = (max - min) / median of the mean, above 10 % marked *. Mean, p50, p95, p99 are medians over the repeats. Each build setting ran in its own fresh process.

**Exact search:** 22.192 ms per query = 22.2 ns per distance (straight scan).

## M = 8, efConstruction = 100

Build: 236.2 s (3.9 min). Index memory (managed heap added by the build): 88.3 MB, of which layer-0 array 64.8 MB (computed) and one search thread's visited array 3.8 MB; each further searching thread adds 3.8 MB. Base vectors 488.3 MB. Process peak working set 603 MB. Top layer 6; layer-0 links per node 8.30 (limit 16).

| efSearch | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | ns/distance (exact: 22.2) |
|---|---|---|---|---|---|---|---|
| 10 | 0.0780 | 269 | 0.034 (6 %) | 0.033 | 0.048 | 0.066 | 126.2 |
| 16 | 0.1074 | 366 | 0.052 (4 %) | 0.049 | 0.073 | 0.095 | 141.7 |
| 32 | 0.1677 | 600 | 0.092 (0 %) | 0.085 | 0.133 | 0.165 | 152.9 |
| 64 | 0.2501 | 1016 | 0.160 (10 %) | 0.150 | 0.228 | 0.297 | 157.5 |
| 128 | 0.3621 | 1764 | 0.309 (0 %) | 0.285 | 0.450 | 0.546 | 175.2 |
| 256 | 0.4839 | 3035 | 0.583 (0 %) | 0.543 | 0.862 | 1.120 | 192.2 |
| 512 | 0.5901 | 5061 | 1.048 (0 %) | 1.017 | 1.499 | 1.863 | 207.2 |

## M = 8, efConstruction = 200

Build: 458.0 s (7.6 min). Index memory (managed heap added by the build): 88.3 MB, of which layer-0 array 64.8 MB (computed) and one search thread's visited array 3.8 MB; each further searching thread adds 3.8 MB. Base vectors 488.3 MB. Process peak working set 598 MB. Top layer 6; layer-0 links per node 9.80 (limit 16).

| efSearch | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | ns/distance (exact: 22.2) |
|---|---|---|---|---|---|---|---|
| 10 | 0.0834 | 272 | 0.036 (3 %) | 0.034 | 0.052 | 0.068 | 134.1 |
| 16 | 0.1185 | 372 | 0.054 (2 %) | 0.049 | 0.073 | 0.105 | 144.2 |
| 32 | 0.1868 | 611 | 0.092 (5 %) | 0.087 | 0.133 | 0.181 | 150.9 |
| 64 | 0.2844 | 1040 | 0.171 (4 %) | 0.159 | 0.252 | 0.328 | 164.9 |
| 128 | 0.4179 | 1808 | 0.322 (1 %) | 0.295 | 0.487 | 0.607 | 178.1 |
| 256 | 0.5658 | 3100 | 0.606 (1 %) | 0.571 | 0.903 | 1.106 | 195.4 |
| 512 | 0.7013 | 5149 | 1.099 (1 %) | 1.073 | 1.560 | 1.868 | 213.5 |

## M = 16, efConstruction = 100

Build: 375.1 s (6.3 min). Index memory (managed heap added by the build): 147.1 MB, of which layer-0 array 125.9 MB (computed) and one search thread's visited array 3.8 MB; each further searching thread adds 3.8 MB. Base vectors 488.3 MB. Process peak working set 657 MB. Top layer 4; layer-0 links per node 16.50 (limit 32).

| efSearch | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | ns/distance (exact: 22.2) |
|---|---|---|---|---|---|---|---|
| 10 | 0.1926 | 493 | 0.058 (1 %) | 0.056 | 0.085 | 0.107 | 118.4 |
| 16 | 0.2567 | 672 | 0.088 (3 %) | 0.082 | 0.126 | 0.160 | 130.9 |
| 32 | 0.3759 | 1085 | 0.151 (1 %) | 0.144 | 0.215 | 0.264 | 139.2 |
| 64 | 0.5112 | 1789 | 0.269 (1 %) | 0.255 | 0.390 | 0.487 | 150.1 |
| 128 | 0.6573 | 2987 | 0.477 (1 %) | 0.471 | 0.685 | 0.833 | 159.6 |
| 256 | 0.7779 | 4914 | 0.838 (2 %) | 0.854 | 1.189 | 1.443 | 170.6 |
| 512 | 0.8565 | 8059 | 1.458 (8 %) | 1.493 | 1.992 | 2.332 | 180.9 |

## M = 16, efConstruction = 200

Build: 659.7 s (11.0 min). Index memory (managed heap added by the build): 147.1 MB, of which layer-0 array 125.9 MB (computed) and one search thread's visited array 3.8 MB; each further searching thread adds 3.8 MB. Base vectors 488.3 MB. Process peak working set 653 MB. Top layer 4; layer-0 links per node 19.73 (limit 32).

| efSearch | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | ns/distance (exact: 22.2) |
|---|---|---|---|---|---|---|---|
| 10 | 0.2122 | 504 | 0.066 (3 %) | 0.061 | 0.096 | 0.117 | 131.7 |
| 16 | 0.2863 | 687 | 0.091 (3 %) | 0.083 | 0.125 | 0.168 | 132.0 |
| 32 | 0.4194 | 1112 | 0.158 (1 %) | 0.150 | 0.226 | 0.266 | 142.1 |
| 64 | 0.5703 | 1832 | 0.278 (1 %) | 0.265 | 0.398 | 0.487 | 151.5 |
| 128 | 0.7246 | 3054 | 0.494 (0 %) | 0.482 | 0.729 | 1.006 | 161.8 |
| 256 | 0.8488 | 5050 | 0.870 (1 %) | 0.868 | 1.293 | 1.651 | 172.4 |
| 512 | 0.9211 | 8339 | 1.512 (2 %) | 1.544 | 2.144 | 2.582 | 181.3 |

## M = 32, efConstruction = 100

Build: 534.7 s (8.9 min). Index memory (managed heap added by the build): 268.1 MB, of which layer-0 array 248.0 MB (computed) and one search thread's visited array 3.8 MB; each further searching thread adds 3.8 MB. Base vectors 488.3 MB. Process peak working set 778 MB. Top layer 3; layer-0 links per node 26.17 (limit 64).

| efSearch | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | ns/distance (exact: 22.2) |
|---|---|---|---|---|---|---|---|
| 10 | 0.3527 | 851 | 0.092 (1 %) | 0.088 | 0.137 | 0.174 | 108.6 |
| 16 | 0.4588 | 1143 | 0.135 (4 %) | 0.126 | 0.192 | 0.259 | 118.1 |
| 32 | 0.6258 | 1784 | 0.227 (1 %) | 0.225 | 0.330 | 0.388 | 127.0 |
| 64 | 0.7707 | 2813 | 0.379 (1 %) | 0.384 | 0.537 | 0.679 | 134.6 |
| 128 | 0.8772 | 4504 | 0.642 (1 %) | 0.652 | 0.894 | 1.242 | 142.5 |
| 256 | 0.9379 | 7351 | 1.111 (1 %) | 1.121 | 1.575 | 2.113 | 151.2 |
| 512 | 0.9664 | 12395 | 1.935 (0 %) | 1.982 | 2.752 | 2.998 | 156.1 |

## M = 32, efConstruction = 200

Build: 985.8 s (16.4 min). Index memory (managed heap added by the build): 268.1 MB, of which layer-0 array 248.0 MB (computed) and one search thread's visited array 3.8 MB; each further searching thread adds 3.8 MB. Base vectors 488.3 MB. Process peak working set 774 MB. Top layer 3; layer-0 links per node 32.95 (limit 64).

| efSearch | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | ns/distance (exact: 22.2) |
|---|---|---|---|---|---|---|---|
| 10 | 0.3968 | 898 | 0.096 (1 %) | 0.092 | 0.141 | 0.166 | 107.2 |
| 16 | 0.5068 | 1197 | 0.136 (2 %) | 0.129 | 0.198 | 0.236 | 113.5 |
| 32 | 0.6739 | 1874 | 0.234 (1 %) | 0.227 | 0.344 | 0.422 | 125.0 |
| 64 | 0.8123 | 2982 | 0.393 (1 %) | 0.393 | 0.547 | 0.697 | 131.6 |
| 128 | 0.9087 | 4864 | 0.683 (0 %) | 0.689 | 0.921 | 1.207 | 140.4 |
| 256 | 0.9590 | 8122 | 1.187 (2 %) | 1.204 | 1.638 | 2.035 | 146.1 |
| 512 | 0.9816 | 13952 | 2.103 (2 %) | 2.133 | 2.933 | 3.168 | 150.8 |

Total run time 60.7 min.
