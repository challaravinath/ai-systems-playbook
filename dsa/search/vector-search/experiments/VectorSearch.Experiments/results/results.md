# IVF on SIFT1M: recall@10 and time vs nprobe

Run 2026-12-10 20:35. Machine: Intel Core Ultra 5 225U, 14 logical processors (class 1: 4 logical processors, class 0: 10 logical processors), Microsoft Windows 10.0.26300, .NET 10.0.12, Vector<float>.Count = 8.
Data: SIFT1M (TEXMEX, CC0). Base 1,000,000 x 128, learn 100,000, queries 10,000; answer key: the shipped ground truth. Squared L2, k = 10. k-means on the learn set, seed 1, at most 20 rounds.
Recall@10 by ids against the answer key, over all queries. Time: each search first warmed up unpinned until two 250 ms batches agree within 5 % and the JIT compiles nothing new; then the first 1,000 queries, one at a time, one thread pinned to a fastest-class core at high priority, 50 warm-up queries, each query timed on its own; medians over 3 repeats, alternating which search goes first; spread = (max - min) / median of the mean, above 10 % marked *. A and B timed together. Cost check: A's time per distance (centroids plus vectors scanned) must stay within 1.6x exact search's time per vector, or the run stops. Each part ran in its own fresh process.
A = contiguous lists (the index). B = ids only, pointing back into the base set (same results, checked).

**Exact search:** recall@10 0.9994, 21.815 ms per query (spread 1.8 %).

## nlist = 256

k-means: 20 rounds, converged False, empty-cluster reseeds 0, cost 9.106E+009 in round 1, 5.717E+009 in the last round, 2.2 s. Build: 0.8 s. List sizes: min 544, max 8,821, mean 3,906, standard deviation 1,189.

Same-work check passed: at nprobe = 256, IVF took 23.450 ms vs exact 21.815 ms (7 % apart, limit 20 %).

| nprobe | recall@10 | share of base scanned | A ms/query (spread) | B ms/query (spread) | B / A |
|---|---|---|---|---|---|
| 1 | 0.4973 | 0.43% | 0.106 (5 %) | 0.571 (4 %) | 5.41 |
| 2 | 0.6801 | 0.85% | 0.205 (0 %) | 1.025 (13 % *) | 5.01 |
| 4 | 0.8332 | 1.69% | 0.399 (1 %) | 2.393 (9 %) | 6.01 |
| 8 | 0.9373 | 3.34% | 0.778 (0 %) | 4.665 (1 %) | 6.00 |
| 16 | 0.9839 | 6.59% | 1.536 (2 %) | 9.278 (4 %) | 6.04 |
| 32 | 0.9978 | 12.93% | 2.974 (2 %) | 17.712 (2 %) | 5.96 |
| 64 | 0.9994 | 25.34% | 5.877 (1 %) | 34.208 (2 %) | 5.82 |
| 128 | 0.9994 | 49.44% | 11.412 (1 %) | 67.306 (3 %) | 5.90 |
| 256 | 0.9994 | 100.00% | 23.450 (2 %) | 134.874 (3 %) | 5.75 |

## nlist = 512

k-means: 20 rounds, converged False, empty-cluster reseeds 0, cost 8.314E+009 in round 1, 5.332E+009 in the last round, 3.8 s. Build: 2.2 s. List sizes: min 137, max 6,928, mean 1,953, standard deviation 743.

Same-work check passed: at nprobe = 512, IVF took 24.024 ms vs exact 21.815 ms (10 % apart, limit 20 %).

| nprobe | recall@10 | share of base scanned | A ms/query (spread) | B ms/query (spread) | B / A |
|---|---|---|---|---|---|
| 1 | 0.4488 | 0.22% | 0.064 (3 %) | 0.306 (7 %) | 4.79 |
| 2 | 0.6206 | 0.44% | 0.115 (3 %) | 0.639 (4 %) | 5.55 |
| 4 | 0.7770 | 0.88% | 0.220 (2 %) | 1.225 (11 % *) | 5.56 |
| 8 | 0.8962 | 1.74% | 0.424 (0 %) | 2.594 (1 %) | 6.12 |
| 16 | 0.9636 | 3.42% | 0.834 (2 %) | 5.056 (2 %) | 6.06 |
| 32 | 0.9919 | 6.69% | 1.619 (0 %) | 9.508 (7 %) | 5.87 |
| 64 | 0.9987 | 13.03% | 3.126 (2 %) | 18.888 (1 %) | 6.04 |
| 128 | 0.9994 | 25.28% | 6.084 (1 %) | 37.115 (1 %) | 6.10 |
| 256 | 0.9994 | 49.25% | 11.889 (1 %) | 71.476 (1 %) | 6.01 |
| 512 | 0.9994 | 100.00% | 24.024 (1 %) | 143.874 (7 %) | 5.99 |

## nlist = 1024

k-means: 20 rounds, converged False, empty-cluster reseeds 0, cost 7.651E+009 in round 1, 4.961E+009 in the last round, 7.7 s. Build: 5.0 s. List sizes: min 0, max 3,823, mean 977, standard deviation 432.

Same-work check passed: at nprobe = 1024, IVF took 25.480 ms vs exact 21.815 ms (17 % apart, limit 20 %).

| nprobe | recall@10 | share of base scanned | A ms/query (spread) | B ms/query (spread) | B / A |
|---|---|---|---|---|---|
| 1 | 0.4018 | 0.12% | 0.046 (22 % *) | 0.155 (6 %) | 3.40 |
| 2 | 0.5603 | 0.23% | 0.076 (3 %) | 0.326 (4 %) | 4.29 |
| 4 | 0.7154 | 0.46% | 0.132 (2 %) | 0.687 (4 %) | 5.23 |
| 8 | 0.8445 | 0.91% | 0.250 (1 %) | 1.399 (4 %) | 5.60 |
| 16 | 0.9326 | 1.80% | 0.468 (2 %) | 2.705 (7 %) | 5.78 |
| 32 | 0.9782 | 3.51% | 0.918 (1 %) | 5.207 (7 %) | 5.67 |
| 64 | 0.9951 | 6.82% | 1.741 (2 %) | 10.387 (0 %) | 5.97 |
| 128 | 0.9991 | 13.21% | 3.366 (1 %) | 20.056 (2 %) | 5.96 |
| 256 | 0.9994 | 25.53% | 6.535 (2 %) | 37.949 (1 %) | 5.81 |
| 512 | 0.9994 | 48.94% | 12.571 (0 %) | 73.341 (8 %) | 5.83 |
| 1024 | 0.9994 | 100.00% | 25.480 (0 %) | 137.555 (2 %) | 5.40 |

## nlist = 2048

k-means: 20 rounds, converged False, empty-cluster reseeds 0, cost 7.009E+009 in round 1, 4.590E+009 in the last round, 17.3 s. Build: 8.7 s. List sizes: min 0, max 3,572, mean 488, standard deviation 285.

**Same-work check FAILED:** at nprobe = 2048, IVF took 27.810 ms vs exact 21.815 ms (27 % apart, limit 20 %). Times for this nlist are not reported.

| nprobe | recall@10 | share of base scanned | A ms/query (spread) | B ms/query (spread) | B / A |
|---|---|---|---|---|---|
| 1 | 0.3668 | 0.07% | not reported | not reported | - |
| 2 | 0.5129 | 0.13% | not reported | not reported | - |
| 4 | 0.6546 | 0.26% | not reported | not reported | - |
| 8 | 0.7876 | 0.51% | not reported | not reported | - |
| 16 | 0.8923 | 0.99% | not reported | not reported | - |
| 32 | 0.9564 | 1.92% | not reported | not reported | - |
| 64 | 0.9871 | 3.70% | not reported | not reported | - |
| 128 | 0.9972 | 7.09% | not reported | not reported | - |
| 256 | 0.9993 | 13.52% | not reported | not reported | - |
| 512 | 0.9994 | 25.67% | not reported | not reported | - |
| 1024 | 0.9994 | 48.84% | not reported | not reported | - |
| 2048 | 0.9994 | 100.00% | not reported | not reported | - |

Total run time 103.4 min.
