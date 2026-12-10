# IVF on Clustered (generated, seed 1): recall@10 and time vs nprobe

Run 2026-12-10 12:44. Machine: Intel Core Ultra 5 225U, 14 logical processors (class 1: 4 logical processors, class 0: 10 logical processors), Microsoft Windows 10.0.26300, .NET 10.0.12, Vector<float>.Count = 8.
Data: Generated: 1,000 Gaussian clusters in 128 dimensions, Zipf sizes 1/(rank + 1) (largest 133,914, smallest 109 base vectors), spread 1.5; 95.3 % of each query's true 10 nearest come from its own cluster. A model, not real embeddings. Base 1,000,000 x 128, learn 100,000, queries 10,000; answer key: exact search, computed when the data was generated. Squared L2, k = 10. k-means on the learn set, seed 1, at most 20 rounds.
Recall@10 by ids against the answer key, over all queries. Time: each search first warmed up unpinned until two 250 ms batches agree within 5 % and the JIT compiles nothing new; then the first 1,000 queries, one at a time, one thread pinned to a fastest-class core at high priority, 50 warm-up queries, each query timed on its own; medians over 3 repeats, alternating which search goes first; spread = (max - min) / median of the mean, above 10 % marked *. A and B timed together. Cost check: A's time per distance (centroids plus vectors scanned) must stay within 3x exact search's time per vector, or the run stops. Each part ran in its own fresh process.
A = contiguous lists (the index). B = ids only, pointing back into the base set (same results, checked).

**Exact search:** recall@10 1.0000, 22.164 ms per query (spread 0.9 %).

## nlist = 256

k-means: 20 rounds, converged False, empty-cluster reseeds 0, cost 5.331E+007 -> 3.119E+007, 2.2 s. Build: 0.7 s. List sizes: min 5, max 12,240, mean 3,906, standard deviation 2,013.

Same-work check passed: at nprobe = 256, IVF took 23.363 ms vs exact 22.164 ms (5 % apart, limit 20 %).

| nprobe | recall@10 | share of base scanned | A ms/query (spread) | B ms/query (spread) | B / A |
|---|---|---|---|---|---|
| 1 | 0.4791 | 0.49% | 0.127 (1 %) | 0.704 (2 %) | 5.56 |
| 2 | 0.5932 | 1.04% | 0.259 (5 %) | 1.491 (5 %) | 5.76 |
| 4 | 0.7074 | 2.16% | 0.533 (0 %) | 2.969 (5 %) | 5.57 |
| 8 | 0.8215 | 4.44% | 1.093 (1 %) | 6.194 (10 % *) | 5.67 |
| 16 | 0.9209 | 9.06% | 2.173 (5 %) | 12.123 (5 %) | 5.58 |
| 32 | 0.9656 | 18.04% | 4.269 (4 %) | 24.827 (2 %) | 5.82 |
| 64 | 0.9899 | 32.72% | 7.594 (1 %) | 45.507 (4 %) | 5.99 |
| 128 | 0.9990 | 55.49% | 12.930 (0 %) | 77.402 (1 %) | 5.99 |
| 256 | 1.0000 | 100.00% | 23.363 (1 %) | 139.523 (2 %) | 5.97 |

## nlist = 512

k-means: 20 rounds, converged False, empty-cluster reseeds 0, cost 5.147E+007 -> 3.002E+007, 4.7 s. Build: 2.3 s. List sizes: min 0, max 7,176, mean 1,953, standard deviation 1,125.

Same-work check passed: at nprobe = 512, IVF took 24.735 ms vs exact 22.164 ms (12 % apart, limit 20 %).

| nprobe | recall@10 | share of base scanned | A ms/query (spread) | B ms/query (spread) | B / A |
|---|---|---|---|---|---|
| 1 | 0.4495 | 0.26% | 0.072 (10 %) | 0.364 (5 %) | 5.08 |
| 2 | 0.5526 | 0.53% | 0.140 (3 %) | 0.737 (4 %) | 5.26 |
| 4 | 0.6622 | 1.10% | 0.280 (1 %) | 1.658 (1 %) | 5.93 |
| 8 | 0.7706 | 2.24% | 0.559 (1 %) | 3.313 (10 %) | 5.93 |
| 16 | 0.8694 | 4.56% | 1.118 (5 %) | 6.803 (1 %) | 6.08 |
| 32 | 0.9450 | 9.14% | 2.164 (1 %) | 13.389 (7 %) | 6.19 |
| 64 | 0.9782 | 17.46% | 4.131 (2 %) | 25.650 (5 %) | 6.21 |
| 128 | 0.9938 | 30.54% | 7.289 (1 %) | 43.587 (10 %) | 5.98 |
| 256 | 0.9993 | 54.12% | 13.230 (2 %) | 77.865 (10 %) | 5.89 |
| 512 | 1.0000 | 100.00% | 24.735 (3 %) | 145.568 (25 % *) | 5.89 |

## nlist = 1024

k-means: 20 rounds, converged False, empty-cluster reseeds 0, cost 4.942E+007 -> 2.893E+007, 8.6 s. Build: 4.7 s. List sizes: min 0, max 4,306, mean 977, standard deviation 653.

Same-work check passed: at nprobe = 1024, IVF took 25.384 ms vs exact 22.164 ms (15 % apart, limit 20 %).

| nprobe | recall@10 | share of base scanned | A ms/query (spread) | B ms/query (spread) | B / A |
|---|---|---|---|---|---|
| 1 | 0.4018 | 0.14% | 0.050 (4 %) | 0.155 (2 %) | 3.11 |
| 2 | 0.5114 | 0.29% | 0.087 (5 %) | 0.297 (1 %) | 3.42 |
| 4 | 0.6194 | 0.58% | 0.160 (0 %) | 0.571 (1 %) | 3.56 |
| 8 | 0.7256 | 1.16% | 0.308 (1 %) | 1.125 (1 %) | 3.65 |
| 16 | 0.8206 | 2.32% | 0.606 (3 %) | 2.216 (0 %) | 3.66 |
| 32 | 0.9061 | 4.60% | 1.191 (2 %) | 4.461 (3 %) | 3.74 |
| 64 | 0.9647 | 8.86% | 2.264 (3 %) | 8.616 (1 %) | 3.81 |
| 128 | 0.9866 | 16.36% | 4.101 (1 %) | 15.719 (1 %) | 3.83 |
| 256 | 0.9958 | 29.71% | 7.644 (3 %) | 28.543 (2 %) | 3.73 |
| 512 | 0.9996 | 55.64% | 14.282 (2 %) | 53.018 (2 %) | 3.71 |
| 1024 | 1.0000 | 100.00% | 25.384 (0 %) | 97.333 (1 %) | 3.83 |

## nlist = 2048

k-means: 20 rounds, converged False, empty-cluster reseeds 0, cost 4.718E+007 -> 2.775E+007, 19.8 s. Build: 8.5 s. List sizes: min 0, max 3,429, mean 488, standard deviation 432.

**Same-work check FAILED:** at nprobe = 2048, IVF took 27.668 ms vs exact 22.164 ms (25 % apart, limit 20 %). Times for this nlist are not reported.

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

Total run time 102.8 min.
