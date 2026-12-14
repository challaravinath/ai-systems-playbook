# IVF on Clustered (generated, seed 1): recall@10 and time vs nprobe

Run 2026-12-10 23:15. Machine: Intel Core Ultra 5 225U, 14 logical processors (class 1: 4 logical processors, class 0: 10 logical processors), Microsoft Windows 10.0.26300, .NET 10.0.12, Vector<float>.Count = 8.
Data: Generated: 1,000 Gaussian clusters in 128 dimensions, Zipf sizes 1/(rank + 1) (largest 133,914, smallest 109 base vectors), spread 1.5; 95.3 % of each query's true 10 nearest come from its own cluster. A model, not real embeddings. Base 1,000,000 x 128, learn 100,000, queries 10,000; answer key: exact search, computed when the data was generated. Squared L2, k = 10. k-means on the learn set, seed 1, at most 20 rounds.
Recall@10 by ids against the answer key, over all queries. Time: each search first warmed up unpinned until two 250 ms batches agree within 5 % and the JIT compiles nothing new; then the first 1,000 queries, one at a time, one thread pinned to a fastest-class core at high priority, 50 warm-up queries, each query timed on its own; medians over 3 repeats, alternating which search goes first; spread = (max - min) / median of the mean, above 10 % marked *. A and B timed together. Cost check: A's time per distance (centroids plus vectors scanned) must stay within 1.6x exact search's time per vector, or the run stops. Each part ran in its own fresh process.
A = contiguous lists (the index). B = ids only, pointing back into the base set (same results, checked).

**Exact search:** recall@10 1.0000, 21.820 ms per query (spread 2.5 %).

## nlist = 256

k-means: 20 rounds, converged False, empty-cluster reseeds 0, cost 5.331E+007 in round 1, 3.119E+007 in the last round, 2.4 s. Build: 0.7 s. List sizes: min 5, max 12,240, mean 3,906, standard deviation 2,013.

Same-work check passed: at nprobe = 256, IVF took 23.714 ms vs exact 21.820 ms (9 % apart, limit 20 %).

| nprobe | recall@10 | share of base scanned | A ms/query (spread) | B ms/query (spread) | B / A |
|---|---|---|---|---|---|
| 1 | 0.4791 | 0.49% | 0.121 (3 %) | 0.703 (1 %) | 5.83 |
| 2 | 0.5932 | 1.04% | 0.241 (3 %) | 1.493 (3 %) | 6.20 |
| 4 | 0.7074 | 2.16% | 0.493 (1 %) | 2.998 (5 %) | 6.08 |
| 8 | 0.8215 | 4.44% | 1.003 (2 %) | 6.102 (9 %) | 6.08 |
| 16 | 0.9209 | 9.06% | 2.037 (1 %) | 12.704 (4 %) | 6.24 |
| 32 | 0.9656 | 18.04% | 4.291 (5 %) | 24.698 (7 %) | 5.76 |
| 64 | 0.9899 | 32.72% | 7.341 (4 %) | 45.809 (2 %) | 6.24 |
| 128 | 0.9990 | 55.49% | 12.550 (1 %) | 77.329 (3 %) | 6.16 |
| 256 | 1.0000 | 100.00% | 23.714 (4 %) | 138.442 (4 %) | 5.84 |

## nlist = 512

k-means: 20 rounds, converged False, empty-cluster reseeds 0, cost 5.147E+007 in round 1, 3.002E+007 in the last round, 3.7 s. Build: 1.9 s. List sizes: min 0, max 7,176, mean 1,953, standard deviation 1,125.

Same-work check passed: at nprobe = 512, IVF took 25.385 ms vs exact 21.820 ms (16 % apart, limit 20 %).

| nprobe | recall@10 | share of base scanned | A ms/query (spread) | B ms/query (spread) | B / A |
|---|---|---|---|---|---|
| 1 | 0.4495 | 0.26% | 0.075 (5 %) | 0.364 (4 %) | 4.85 |
| 2 | 0.5526 | 0.53% | 0.137 (3 %) | 0.801 (2 %) | 5.83 |
| 4 | 0.6622 | 1.10% | 0.273 (3 %) | 1.477 (11 % *) | 5.42 |
| 8 | 0.7706 | 2.24% | 0.545 (1 %) | 3.194 (2 %) | 5.87 |
| 16 | 0.8694 | 4.56% | 1.095 (3 %) | 6.768 (1 %) | 6.18 |
| 32 | 0.9450 | 9.14% | 2.183 (1 %) | 13.444 (2 %) | 6.16 |
| 64 | 0.9782 | 17.46% | 4.215 (2 %) | 25.394 (4 %) | 6.03 |
| 128 | 0.9938 | 30.54% | 7.362 (0 %) | 44.481 (3 %) | 6.04 |
| 256 | 0.9993 | 54.12% | 13.188 (0 %) | 78.625 (3 %) | 5.96 |
| 512 | 1.0000 | 100.00% | 25.385 (7 %) | 141.107 (6 %) | 5.56 |

## nlist = 1024

k-means: 20 rounds, converged False, empty-cluster reseeds 0, cost 4.942E+007 in round 1, 2.893E+007 in the last round, 9.3 s. Build: 4.7 s. List sizes: min 0, max 4,306, mean 977, standard deviation 653.

**Same-work check FAILED:** at nprobe = 1024, IVF took 26.518 ms vs exact 21.820 ms (22 % apart, limit 20 %). Times for this nlist are not reported.

| nprobe | recall@10 | share of base scanned | A ms/query (spread) | B ms/query (spread) | B / A |
|---|---|---|---|---|---|
| 1 | 0.4018 | 0.14% | not reported | not reported | - |
| 2 | 0.5114 | 0.29% | not reported | not reported | - |
| 4 | 0.6194 | 0.58% | not reported | not reported | - |
| 8 | 0.7256 | 1.16% | not reported | not reported | - |
| 16 | 0.8206 | 2.32% | not reported | not reported | - |
| 32 | 0.9061 | 4.60% | not reported | not reported | - |
| 64 | 0.9647 | 8.86% | not reported | not reported | - |
| 128 | 0.9866 | 16.36% | not reported | not reported | - |
| 256 | 0.9958 | 29.71% | not reported | not reported | - |
| 512 | 0.9996 | 55.64% | not reported | not reported | - |
| 1024 | 1.0000 | 100.00% | not reported | not reported | - |

## nlist = 2048

k-means: 20 rounds, converged False, empty-cluster reseeds 0, cost 4.718E+007 in round 1, 2.775E+007 in the last round, 18.3 s. Build: 7.7 s. List sizes: min 0, max 3,429, mean 488, standard deviation 432.

**Same-work check FAILED:** at nprobe = 2048, IVF took 27.466 ms vs exact 21.820 ms (26 % apart, limit 20 %). Times for this nlist are not reported.

| nprobe | recall@10 | share of base scanned | A ms/query (spread) | B ms/query (spread) | B / A |
|---|---|---|---|---|---|
| 1 | 0.3669 | 0.09% | not reported | not reported | - |
| 2 | 0.4775 | 0.17% | not reported | not reported | - |
| 4 | 0.5867 | 0.34% | not reported | not reported | - |
| 8 | 0.6914 | 0.68% | not reported | not reported | - |
| 16 | 0.7886 | 1.33% | not reported | not reported | - |
| 32 | 0.8719 | 2.58% | not reported | not reported | - |
| 64 | 0.9424 | 4.93% | not reported | not reported | - |
| 128 | 0.9818 | 9.22% | not reported | not reported | - |
| 256 | 0.9926 | 16.95% | not reported | not reported | - |
| 512 | 0.9979 | 32.05% | not reported | not reported | - |
| 1024 | 0.9998 | 61.05% | not reported | not reported | - |
| 2048 | 1.0000 | 100.00% | not reported | not reported | - |

Total run time 115.9 min.
