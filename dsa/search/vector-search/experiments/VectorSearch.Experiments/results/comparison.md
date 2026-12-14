# IVF vs HNSW on SIFT1M at the same recall

Run 2026-12-11 00:31. Machine: Intel Core Ultra 5 225U, 14 logical processors (class 1: 4 logical processors, class 0: 10 logical processors), Microsoft Windows 10.0.26300, .NET 10.0.12, Vector<float>.Count = 8.
Data: SIFT1M (TEXMEX, CC0). Base 1,000,000 x 128, learn 100,000, queries 10,000; answer key: the shipped ground truth. Squared L2, k = 10, seed 1.
Settings: for each target, the setting with the lowest mean time in that index's own sweep whose recall@10 reaches the target (IVF rows whose sweep time was not trusted are skipped). Sweeps read from results.csv and results-hnsw.csv.
Both indexes rebuilt in one fresh process per target and built on the same pinned core. Recall@10 and distances per query re-measured over all queries. Time: each search first warmed up unpinned until two 250 ms batches agree within 5 % and the JIT compiles nothing new; then the first 1,000 queries, one at a time, one thread pinned to a fastest-class core at high priority, 50 warm-up queries, each query timed on its own; medians over 3 repeats, alternating which search goes first; spread = (max - min) / median of the mean, above 10 % marked *.
Memory: managed heap added by the build. IVF keeps its own copy of the vectors in list order, so its figure includes them; HNSW reads the shared base vectors, so its figure is the graph plus one search thread's visited array (n ints, 3.8 MB at 1,000,000).

## Recall@10 at least 0.95

| index | setting | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | build s | memory MB |
|---|---|---|---|---|---|---|---|---|---|
| IVF | nlist 512; nprobe 16 | 0.9636 | 34,720 | 0.903 (0 %) | 0.859 | 1.220 | 1.544 | 20.8 | 492.4 |
| HNSW | M 16; efC 100; efSearch 64 | 0.9519 | 1,138 | 0.193 (1 %) | 0.196 | 0.235 | 0.256 | 246.6 | 147.0 |

## Recall@10 at least 0.98

| index | setting | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | build s | memory MB |
|---|---|---|---|---|---|---|---|---|---|
| IVF | nlist 256; nprobe 16 | 0.9839 | 66,153 | 1.652 (1 %) | 1.622 | 2.004 | 2.532 | 10.5 | 492.3 |
| HNSW | M 16; efC 100; efSearch 128 | 0.9821 | 1,967 | 0.388 (1 %) | 0.397 | 0.475 | 0.522 | 260.6 | 147.0 |

Total run time 9.7 min.
