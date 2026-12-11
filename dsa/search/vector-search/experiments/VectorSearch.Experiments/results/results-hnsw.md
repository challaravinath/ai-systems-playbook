# HNSW on SIFT1M: recall@10, work and time vs efSearch

Run 2026-12-10 21:19. Machine: Intel Core Ultra 5 225U, 14 logical processors (class 1: 4 logical processors, class 0: 10 logical processors), Microsoft Windows 10.0.26300, .NET 10.0.12, Vector<float>.Count = 8.
Data: SIFT1M (TEXMEX, CC0). Base 1,000,000 x 128, learn 100,000, queries 10,000; answer key: the shipped ground truth. Squared L2, k = 10. Heuristic neighbour selection, Mmax0 = 2M, mL = 1/ln M, seed 1, built single-threaded on the same pinned core as the searches.
Time: each search first warmed up unpinned until two 250 ms batches agree within 5 % and the JIT compiles nothing new; then the first 1,000 queries, one at a time, one thread pinned to a fastest-class core at high priority, 50 warm-up queries, each query timed on its own; medians over 3 repeats, alternating which search goes first; spread = (max - min) / median of the mean, above 10 % marked *. Mean, p50, p95, p99 are medians over the repeats. Each build setting ran in its own fresh process.

**Exact search:** 21.947 ms per query = 21.9 ns per distance (straight scan).

## M = 8, efConstruction = 100

Build: 187.1 s (3.1 min). Index memory (managed heap added by the build): 88.3 MB, of which layer-0 array 64.8 MB (computed) and one search thread's visited array 3.8 MB; each further searching thread adds 3.8 MB. Base vectors 488.3 MB. Process peak working set 620 MB. Top layer 6; layer-0 links per node 11.49 (limit 16).

| efSearch | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | ns/distance (exact: 21.9) |
|---|---|---|---|---|---|---|---|
| 10 | 0.5542 | 232 | 0.043 (11 % *) | 0.039 | 0.059 | 0.077 | 184.1 |
| 16 | 0.6539 | 296 | 0.056 (28 % *) | 0.052 | 0.077 | 0.097 | 188.9 |
| 32 | 0.7845 | 448 | 0.089 (8 %) | 0.086 | 0.118 | 0.141 | 198.3 |
| 64 | 0.8815 | 724 | 0.145 (2 %) | 0.144 | 0.180 | 0.216 | 200.7 |
| 128 | 0.9434 | 1244 | 0.258 (3 %) | 0.260 | 0.309 | 0.365 | 207.7 |
| 256 | 0.9761 | 2203 | 0.470 (3 %) | 0.479 | 0.553 | 0.608 | 213.6 |
| 512 | 0.9890 | 3925 | 0.884 (2 %) | 0.899 | 1.037 | 1.492 | 225.2 |

## M = 8, efConstruction = 200

Build: 352.5 s (5.9 min). Index memory (managed heap added by the build): 88.3 MB, of which layer-0 array 64.8 MB (computed) and one search thread's visited array 3.8 MB; each further searching thread adds 3.8 MB. Base vectors 488.3 MB. Process peak working set 598 MB. Top layer 6; layer-0 links per node 11.78 (limit 16).

| efSearch | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | ns/distance (exact: 21.9) |
|---|---|---|---|---|---|---|---|
| 10 | 0.5589 | 234 | 0.041 (26 % *) | 0.039 | 0.058 | 0.073 | 175.0 |
| 16 | 0.6610 | 299 | 0.056 (34 % *) | 0.054 | 0.077 | 0.090 | 186.8 |
| 32 | 0.7909 | 452 | 0.089 (1 %) | 0.087 | 0.117 | 0.142 | 197.5 |
| 64 | 0.8894 | 733 | 0.147 (5 %) | 0.145 | 0.185 | 0.222 | 200.4 |
| 128 | 0.9502 | 1262 | 0.266 (2 %) | 0.268 | 0.320 | 0.389 | 211.0 |
| 256 | 0.9790 | 2235 | 0.476 (2 %) | 0.484 | 0.568 | 0.646 | 213.2 |
| 512 | 0.9906 | 3987 | 0.900 (1 %) | 0.915 | 1.056 | 1.510 | 225.6 |

## M = 16, efConstruction = 100

Build: 262.2 s (4.4 min). Index memory (managed heap added by the build): 147.1 MB, of which layer-0 array 125.9 MB (computed) and one search thread's visited array 3.8 MB; each further searching thread adds 3.8 MB. Base vectors 488.3 MB. Process peak working set 656 MB. Top layer 4; layer-0 links per node 18.81 (limit 32).

| efSearch | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | ns/distance (exact: 21.9) |
|---|---|---|---|---|---|---|---|
| 10 | 0.6873 | 350 | 0.061 (23 % *) | 0.058 | 0.085 | 0.106 | 173.7 |
| 16 | 0.7810 | 449 | 0.080 (18 % *) | 0.077 | 0.111 | 0.130 | 178.7 |
| 32 | 0.8865 | 689 | 0.128 (2 %) | 0.127 | 0.167 | 0.196 | 185.8 |
| 64 | 0.9519 | 1138 | 0.221 (5 %) | 0.224 | 0.273 | 0.334 | 193.8 |
| 128 | 0.9821 | 1967 | 0.376 (4 %) | 0.378 | 0.464 | 1.083 | 191.2 |
| 256 | 0.9934 | 3445 | 0.701 (0 %) | 0.720 | 0.856 | 1.004 | 203.3 |
| 512 | 0.9969 | 6020 | 1.254 (1 %) | 1.274 | 1.552 | 2.134 | 208.3 |

## M = 16, efConstruction = 200

Build: 509.4 s (8.5 min). Index memory (managed heap added by the build): 147.1 MB, of which layer-0 array 125.9 MB (computed) and one search thread's visited array 3.8 MB; each further searching thread adds 3.8 MB. Base vectors 488.3 MB. Process peak working set 653 MB. Top layer 4; layer-0 links per node 20.74 (limit 32).

| efSearch | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | ns/distance (exact: 21.9) |
|---|---|---|---|---|---|---|---|
| 10 | 0.7018 | 367 | 0.064 (21 % *) | 0.061 | 0.091 | 0.115 | 174.7 |
| 16 | 0.7949 | 472 | 0.085 (27 % *) | 0.082 | 0.117 | 0.150 | 180.5 |
| 32 | 0.8983 | 728 | 0.138 (14 % *) | 0.137 | 0.182 | 0.218 | 189.4 |
| 64 | 0.9601 | 1209 | 0.233 (3 %) | 0.234 | 0.295 | 0.360 | 192.5 |
| 128 | 0.9868 | 2096 | 0.415 (1 %) | 0.424 | 0.512 | 0.582 | 197.8 |
| 256 | 0.9956 | 3676 | 0.751 (0 %) | 0.772 | 0.918 | 1.036 | 204.2 |
| 512 | 0.9977 | 6426 | 1.356 (0 %) | 1.390 | 1.684 | 2.209 | 211.0 |

## M = 32, efConstruction = 100

Build: 307.1 s (5.1 min). Index memory (managed heap added by the build): 268.1 MB, of which layer-0 array 248.0 MB (computed) and one search thread's visited array 3.8 MB; each further searching thread adds 3.8 MB. Base vectors 488.3 MB. Process peak working set 778 MB. Top layer 3; layer-0 links per node 23.58 (limit 64).

| efSearch | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | ns/distance (exact: 21.9) |
|---|---|---|---|---|---|---|---|
| 10 | 0.7421 | 441 | 0.075 (19 % *) | 0.073 | 0.109 | 0.133 | 170.2 |
| 16 | 0.8271 | 567 | 0.099 (19 % *) | 0.097 | 0.138 | 0.170 | 174.0 |
| 32 | 0.9190 | 876 | 0.149 (9 %) | 0.147 | 0.206 | 0.250 | 170.3 |
| 64 | 0.9687 | 1451 | 0.267 (0 %) | 0.273 | 0.344 | 0.388 | 183.6 |
| 128 | 0.9894 | 2494 | 0.476 (1 %) | 0.487 | 0.611 | 0.721 | 191.1 |
| 256 | 0.9964 | 4318 | 0.809 (5 %) | 0.826 | 1.058 | 1.200 | 187.4 |
| 512 | 0.9979 | 7433 | 1.475 (1 %) | 1.525 | 1.907 | 2.107 | 198.5 |

## M = 32, efConstruction = 200

Build: 641.3 s (10.7 min). Index memory (managed heap added by the build): 268.1 MB, of which layer-0 array 248.0 MB (computed) and one search thread's visited array 3.8 MB; each further searching thread adds 3.8 MB. Base vectors 488.3 MB. Process peak working set 778 MB. Top layer 3; layer-0 links per node 28.94 (limit 64).

| efSearch | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | ns/distance (exact: 21.9) |
|---|---|---|---|---|---|---|---|
| 10 | 0.7734 | 496 | 0.084 (8 %) | 0.081 | 0.120 | 0.150 | 170.1 |
| 16 | 0.8556 | 642 | 0.113 (10 % *) | 0.111 | 0.158 | 0.201 | 176.1 |
| 32 | 0.9394 | 1004 | 0.184 (12 % *) | 0.184 | 0.239 | 0.324 | 182.9 |
| 64 | 0.9795 | 1680 | 0.315 (1 %) | 0.320 | 0.402 | 0.485 | 187.2 |
| 128 | 0.9944 | 2899 | 0.548 (4 %) | 0.557 | 0.711 | 1.232 | 189.1 |
| 256 | 0.9978 | 5016 | 0.965 (3 %) | 0.993 | 1.288 | 1.738 | 192.4 |
| 512 | 0.9985 | 8601 | 1.718 (0 %) | 1.779 | 2.264 | 2.522 | 199.8 |

Total run time 43.7 min.
