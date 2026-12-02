# IVF on SIFT1M: recall@10 and time vs nprobe

Run 2026-12-02 11:00. Machine: Intel Core Ultra 5 225U, 14 logical processors (class 1: 4 logical processors, class 0: 10 logical processors), Microsoft Windows 10.0.26300, .NET 10.0.12, Vector<float>.Count = 8.
Data: SIFT1M (TEXMEX, CC0): base 1,000,000 x 128, learn 100,000, queries 10,000. Squared L2, k = 10. k-means on the learn set, seed 1, at most 20 rounds.
Recall@10 by ids against the shipped ground truth, over all queries. Time: first 1,000 queries, one at a time, one thread pinned to a fastest-class core at high priority, 50 warm-up queries, Stopwatch, median of 3 repeats with A and B interleaved; spread = (max - min) / median, above 10 % marked *. Each part ran in its own fresh process (see the note in Program.cs).
A = contiguous lists (the index). B = ids only, pointing back into the base set (same results, checked).

**Exact search:** recall@10 0.9994, 33.078 ms per query (spread 4.0 %).

## nlist = 256

k-means: 20 rounds, converged False, empty-cluster reseeds 0, cost 9.106E+009 -> 5.717E+009, 2.6 s. Build: 1.3 s. List sizes: min 544, max 8,821, mean 3,906, standard deviation 1,189.

Same-work check passed: at nprobe = 256, IVF took 29.887 ms vs exact 33.078 ms (10 % apart, limit 20 %).

| nprobe | recall@10 | share of base scanned | A ms/query (spread) | B ms/query (spread) | B / A |
|---|---|---|---|---|---|
| 1 | 0.4973 | 0.43% | 0.145 (111 % *) | 0.479 (26 % *) | 3.30 |
| 2 | 0.6801 | 0.85% | 0.281 (1 %) | 0.915 (1 %) | 3.26 |
| 4 | 0.8332 | 1.69% | 0.543 (4 %) | 1.804 (2 %) | 3.32 |
| 8 | 0.9373 | 3.34% | 0.985 (1 %) | 3.590 (0 %) | 3.64 |
| 16 | 0.9839 | 6.59% | 2.013 (11 % *) | 7.074 (19 % *) | 3.51 |
| 32 | 0.9978 | 12.93% | 3.770 (0 %) | 16.433 (1 %) | 4.36 |
| 64 | 0.9994 | 25.34% | 7.548 (2 %) | 32.205 (3 %) | 4.27 |
| 128 | 0.9994 | 49.44% | 15.079 (2 %) | 61.145 (12 % *) | 4.06 |
| 256 | 0.9994 | 100.00% | 29.887 (1 %) | 124.174 (1 %) | 4.15 |

## nlist = 512

k-means: 20 rounds, converged False, empty-cluster reseeds 0, cost 8.314E+009 -> 5.332E+009, 7.1 s. Build: 3.4 s. List sizes: min 137, max 6,928, mean 1,953, standard deviation 743.

Same-work check passed: at nprobe = 512, IVF took 31.397 ms vs exact 33.078 ms (5 % apart, limit 20 %).

| nprobe | recall@10 | share of base scanned | A ms/query (spread) | B ms/query (spread) | B / A |
|---|---|---|---|---|---|
| 1 | 0.4488 | 0.22% | 0.112 (192 % *) | 0.304 (46 % *) | 2.72 |
| 2 | 0.6206 | 0.44% | 0.157 (23 % *) | 0.578 (7 %) | 3.68 |
| 4 | 0.7770 | 0.88% | 0.292 (9 %) | 1.123 (1 %) | 3.84 |
| 8 | 0.8962 | 1.74% | 0.570 (3 %) | 2.251 (3 %) | 3.95 |
| 16 | 0.9636 | 3.42% | 1.082 (2 %) | 4.399 (0 %) | 4.07 |
| 32 | 0.9919 | 6.69% | 2.132 (5 %) | 8.464 (3 %) | 3.97 |
| 64 | 0.9987 | 13.03% | 4.179 (5 %) | 16.421 (2 %) | 3.93 |
| 128 | 0.9994 | 25.28% | 7.790 (2 %) | 31.096 (15 % *) | 3.99 |
| 256 | 0.9994 | 49.25% | 15.413 (2 %) | 53.694 (0 %) | 3.48 |
| 512 | 0.9994 | 100.00% | 31.397 (1 %) | 109.232 (5 %) | 3.48 |

## nlist = 1024

k-means: 20 rounds, converged False, empty-cluster reseeds 0, cost 7.651E+009 -> 4.961E+009, 14.1 s. Build: 6.4 s. List sizes: min 0, max 3,823, mean 977, standard deviation 432.

Same-work check passed: at nprobe = 1024, IVF took 32.642 ms vs exact 33.078 ms (1 % apart, limit 20 %).

| nprobe | recall@10 | share of base scanned | A ms/query (spread) | B ms/query (spread) | B / A |
|---|---|---|---|---|---|
| 1 | 0.4018 | 0.12% | 0.121 (97 % *) | 0.173 (125 % *) | 1.43 |
| 2 | 0.5603 | 0.23% | 0.095 (15 % *) | 0.291 (3 %) | 3.05 |
| 4 | 0.7154 | 0.46% | 0.161 (1 %) | 0.542 (0 %) | 3.37 |
| 8 | 0.8445 | 0.91% | 0.296 (2 %) | 1.042 (0 %) | 3.52 |
| 16 | 0.9326 | 1.80% | 0.582 (2 %) | 2.034 (0 %) | 3.50 |
| 32 | 0.9782 | 3.51% | 1.131 (2 %) | 3.937 (0 %) | 3.48 |
| 64 | 0.9951 | 6.82% | 2.165 (0 %) | 7.590 (0 %) | 3.51 |
| 128 | 0.9991 | 13.21% | 4.216 (3 %) | 14.684 (0 %) | 3.48 |
| 256 | 0.9994 | 25.53% | 8.240 (1 %) | 28.285 (1 %) | 3.43 |
| 512 | 0.9994 | 48.94% | 15.886 (3 %) | 60.900 (6 %) | 3.83 |
| 1024 | 0.9994 | 100.00% | 32.642 (4 %) | 125.724 (11 % *) | 3.85 |

## nlist = 2048

k-means: 20 rounds, converged False, empty-cluster reseeds 0, cost 7.009E+009 -> 4.590E+009, 31.1 s. Build: 12.9 s. List sizes: min 0, max 3,572, mean 488, standard deviation 285.

Same-work check passed: at nprobe = 2048, IVF took 34.451 ms vs exact 33.078 ms (4 % apart, limit 20 %).

| nprobe | recall@10 | share of base scanned | A ms/query (spread) | B ms/query (spread) | B / A |
|---|---|---|---|---|---|
| 1 | 0.3668 | 0.07% | 0.167 (88 % *) | 0.277 (54 % *) | 1.65 |
| 2 | 0.5129 | 0.13% | 0.091 (8 %) | 0.193 (1 %) | 2.13 |
| 4 | 0.6546 | 0.26% | 0.119 (1 %) | 0.342 (2 %) | 2.88 |
| 8 | 0.7876 | 0.51% | 0.209 (28 % *) | 0.647 (17 % *) | 3.09 |
| 16 | 0.8923 | 0.99% | 0.369 (9 %) | 1.174 (3 %) | 3.18 |
| 32 | 0.9564 | 1.92% | 0.670 (3 %) | 2.216 (1 %) | 3.30 |
| 64 | 0.9871 | 3.70% | 1.283 (1 %) | 4.209 (5 %) | 3.28 |
| 128 | 0.9972 | 7.09% | 2.413 (1 %) | 8.009 (1 %) | 3.32 |
| 256 | 0.9993 | 13.52% | 4.609 (2 %) | 15.284 (2 %) | 3.32 |
| 512 | 0.9994 | 25.67% | 8.797 (1 %) | 28.972 (1 %) | 3.29 |
| 1024 | 0.9994 | 48.84% | 16.937 (4 %) | 55.435 (1 %) | 3.27 |
| 2048 | 0.9994 | 100.00% | 34.451 (4 %) | 125.365 (14 % *) | 3.64 |

Total run time 93.8 min.
