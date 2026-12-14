# IVF vs HNSW on Clustered (generated, seed 1) at the same recall

Run 2026-12-11 01:10. Machine: Intel Core Ultra 5 225U, 14 logical processors (class 1: 4 logical processors, class 0: 10 logical processors), Microsoft Windows 10.0.26300, .NET 10.0.12, Vector<float>.Count = 8.
Data: Generated: 1,000 Gaussian clusters in 128 dimensions, Zipf sizes 1/(rank + 1) (largest 133,914, smallest 109 base vectors), spread 1.5; 95.3 % of each query's true 10 nearest come from its own cluster. A model, not real embeddings. Base 1,000,000 x 128, learn 100,000, queries 10,000; answer key: exact search, computed when the data was generated. Squared L2, k = 10, seed 1.
Settings: for each target, the setting with the lowest mean time in that index's own sweep whose recall@10 reaches the target (IVF rows whose sweep time was not trusted are skipped). Sweeps read from results-clustered.csv and results-hnsw-clustered.csv.
Both indexes rebuilt in one fresh process per target and built on the same pinned core. Recall@10 and distances per query re-measured over all queries. Time: each search first warmed up unpinned until two 250 ms batches agree within 5 % and the JIT compiles nothing new; then the first 1,000 queries, one at a time, one thread pinned to a fastest-class core at high priority, 50 warm-up queries, each query timed on its own; medians over 3 repeats, alternating which search goes first; spread = (max - min) / median of the mean, above 10 % marked *.
Memory: managed heap added by the build. IVF keeps its own copy of the vectors in list order, so its figure includes them; HNSW reads the shared base vectors, so its figure is the graph plus one search thread's visited array (n ints, 3.8 MB at 1,000,000).

## Recall@10 at least 0.95

| index | setting | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | build s | memory MB |
|---|---|---|---|---|---|---|---|---|---|
| IVF | nlist 512; nprobe 64 | 0.9782 | 175,091 | 4.542 (1 %) | 4.471 | 5.135 | 5.555 | 19.6 | 492.4 |
| HNSW | M 32; efC 200; efSearch 256 | 0.9590 | 8,122 | 1.466 (1 %) | 1.485 | 2.002 | 2.520 | 1097.1 | 268.1 |

## Recall@10 at least 0.98

| index | setting | recall@10 | distances/query | mean ms (spread) | p50 | p95 | p99 | build s | memory MB |
|---|---|---|---|---|---|---|---|---|---|
| IVF | nlist 256; nprobe 64 | 0.9899 | 327,433 | 7.936 (1 %) | 7.761 | 8.935 | 9.200 | 11.3 | 492.3 |
| HNSW | M 32; efC 200; efSearch 512 | 0.9816 | 13,952 | 2.604 (0 %) | 2.626 | 3.626 | 4.029 | 1097.3 | 268.1 |

Total run time 39.5 min.
