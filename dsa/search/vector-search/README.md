# Vector Search
### Finding the nearest vectors without checking all of them

> **A two-part series, both parts done.**
> **Part A, IVF.** k-means groups the vectors into lists, and a search looks only in the nearest few.
> **Part B, HNSW.** A graph index. Every vector links to a few near neighbours, and a search walks the links toward the query.
> Both are measured on the same two datasets and compared at the same recall.

**Tracks:** k-means clustering, inverted lists built with a counting sort, size-k heap, SIMD distance (`Vector<T>`), skip-list layers, best-first graph search with two heaps, recall measured against exact search
**Code:** `src/VectorSearch/Shared/` (distances, exact search, the heap), `src/VectorSearch/Ivf/` (k-means, the IVF index), `src/VectorSearch/Hnsw/` (the graph, layer search, neighbour selection). **Tests:** 145, run with `dotnet test`
**Book:** this topic will become a chapter of [From Algorithms to AI Systems](https://leanpub.com/fromalgorithmstoaisystems), with the step-by-step walkthrough and the design decisions.

Built to understand how this works. I'll keep this page focused on the implementation, the measurements and the assumptions behind them.

---

## The problem

A RAG system turns the question into a vector and needs the stored chunks whose vectors are closest to it. The original RAG paper says it plainly: "For query x, we use Maximum Inner Product Search (MIPS) to find the top-K documents" [1].

Checking every vector gives the exact answer, but the work grows with the data. 1,000,000 vectors of 128 numbers is 128 million multiply-adds for every question. An index skips most of them, and pays for it by sometimes missing the true nearest one. The question is how much it skips and how much it misses.

## Where this runs

Two places in a RAG pipeline:

- **Ingest (once).** Chunk, embed, then **build the index** (IVF: k-means, then the lists. HNSW: insert every vector into the graph).
- **Retrieve (every question).** Embed the question, **search the index**, get the nearest chunk ids, and their text goes to the LLM.

Real systems ship this as a setting, not code you write. pgvector: "An IVFFlat index divides vectors into lists, and then searches a subset of those lists that are closest to the query vector" [5], set with `WITH (lists = 100)` when the index is built and `SET ivfflat.probes = 10` at query time. This repo builds what sits behind those numbers.

I built IVF first because it is easier to understand and reason about. It is essentially k-means and a heap, and when it misses a result we can see why. HNSW is the index Qdrant, Elasticsearch and Weaviate document for their vector search [8], so Part B builds it and puts both on the same data.

## Part A. IVF

### The example

Seven chunks of a leave-and-pay policy, with made-up 2-number vectors so it can be followed by hand. A, B, C are about leave. D, E, F are about pay. G ("unused leave is paid out with the last salary of the year") mentions both, so it sits between the groups.

![The seven-point example: two lists, the query nearer the pay list, the true nearest G in the other list](images/seven-point-example.svg)

- k-means makes two lists, leave {A, B, C, G} and pay {D, E, F}.
- The question "Do I get paid for leave I didn't use?" lands at (5.5, 5.5), nearer the pay centroid (16.1 vs 24.5).
- **nprobe 1** scans only the pay list and returns D, the wrong chunk. **nprobe 2** scans both and finds G.

That is IVF's one way to fail, in FAISS's words: "The failure case appears when the cell of the nearest neighbor of a given query is not selected" [3]. Every number above is a test (`SevenPointExample...`).

### What I built

| Step | How | Cost |
|---|---|---|
| Distance | Squared L2 or dot product, 8 floats at a time with `Vector<T>`. A plain loop is kept as the test oracle | O(d) |
| Exact search | Score every vector, keep the best k in a heap whose root is the worst kept so far | O(n d) |
| k-means | k-means++ start, then assign and average, at most 20 rounds | O(rounds n nlist d) |
| Build the lists | Each vector into its nearest centroid's list (the inverted file from Jegou et al. [2]). One array ordered list by list (counting sort) | O(n nlist d) to assign, O(n) to place |
| Search | Rank the centroids, scan only the nprobe nearest lists, same heap | O(nlist d + scanned d) |

A few choices worth knowing:

- **Ties go to the lower id**, so every search returns one exact list and the tests can compare item by item. With all lists scanned, IVF returns exactly what exact search returns (tested), as FAISS says: "Setting nprobe = nlist gives the same result as the brute-force search (but slower)" [4].
- **For this implementation, I require unit-length vectors when using dot product.** The lists are filled and chosen by L2 distance to the centroids, and on unit-length vectors L2 and dot product rank the same (FAISS gives ||x - y||^2 = 2 - 2 <x, y> for normalized vectors [6]). So the list a query probes is chosen by the same rule that filled it, whichever metric scores the vectors inside.
- **An empty cluster takes the vector farthest from its own centroid.** This is how I chose to handle empty clusters. It is not a requirement of k-means. An empty list is a wasted centroid, and moving it to the worst-served vector puts it where it helps most. It can only lower the total k-means cost.
- **Lists sit contiguously in one array.** It costs a copy of the data, and the measurement below shows why it's worth it.
- **One scan loop per metric.** The loop is generic over the metric, so the compiler builds one tight loop for each and nothing is decided per vector. Why that matters is in "When the numbers were wrong" below.

### What I measured

> **Measured** on SIFT1M [7]: 1,000,000 base vectors of 128 numbers, 100,000 for training k-means, 10,000 queries with their true nearest neighbours. SIFT vectors describe images, not text. The shape of the trade-off carries over, the exact numbers belong to this data. One laptop (Intel Core Ultra 5 225U, .NET 10), one question at a time, pinned to a fast core. Recall@10 counts how many of the true 10 nearest each search returns, by id, over all 10,000 queries.

**1. Recall vs the share of data scanned** (nlist 1024. Other nlist values are in [results.md](experiments/VectorSearch.Experiments/results/results.md))

| nprobe | recall@10 | share of data scanned |
|---|---|---|
| 8 | 0.845 | 0.91% |
| 16 | 0.933 | 1.80% |
| 32 | 0.978 | 3.51% |
| 64 | 0.995 | 6.82% |
| 128 | 0.999 | 13.2% |

Scanning 3.5% of the data finds 97.8% of the true neighbours. Time follows the share scanned almost one to one.

**2. Time.** At nprobe 32 a query takes 0.92 ms. Exact search takes 21.8 ms. Both come from the experiment program (1,000 queries, one fast core). BenchmarkDotNet, timing the first 20 queries in its own process, reads 0.96 ms for the same IVF setting.

For exact search BenchmarkDotNet reads 39.8 ms, and that is not noise. In its process, dynamic PGO recompiles exact search's loop into slower code. In one run it ran at 22.3 ms for 6 measurements, then switched to 59.5 ms and stayed there ([log](benchmarks/VectorSearch.Benchmarks/results/benchmark-2026-12-11-exact-switch.log)). With PGO off it reads 23.7 ms. The answers are the same either way. I didn't find which JIT decision causes it. So treat 21.8 ms as what this code does when the JIT compiles it well.

**3. Memory layout.** Storing each list as ids that point back into the data gives the same results, but 5.4 to 6.1 times slower (nprobe 8 and up, nlist 256 to 1024). BenchmarkDotNet at nlist 2048, nprobe 64 reads 3.1 times. The size depends on the setting. The direction doesn't.

**A correction.** My Part A post (2 December) said 1.19 ms against 26 ms, and about 3.5 times for the layout. Those were measured before the two JIT fixes in "When the numbers were wrong". The recall figures haven't changed.

## Part B. HNSW

IVF decides up front which part of the data to look at. HNSW walks a graph instead. Every vector is a node linked to a few near neighbours, and a search hops from node to node, always toward the query.

It borrows its layers from the skip list, and the paper says so: "Similarity of the algorithm to the skip list structure allows straightforward balanced distributed implementation" [9]. It is the same idea as LeetCode 1206 (Design Skiplist). A few nodes live on the upper layers with long links, every node lives on layer 0, and a search starts at the top and drops down a layer when it can't get any closer.

### What I built

| Step | How | Cost |
|---|---|---|
| Level of a new node | Drawn as floor(-ln(u) mL) with mL = 1/ln(M), as in the paper's Algorithm 1 | O(1) |
| Graph storage | Layer 0 is one flat int array with a fixed block of 1 + 2M ints per node, so a node's links sit together. The few nodes above layer 0 get one extra array each | n (1 + 2M) ints on layer 0 |
| Search one layer | Best-first search with two heaps (closest candidate, farthest result) and a visited array. It stops when the nearest candidate is farther than the farthest result (Algorithm 2) | about ef M distances |
| Insert | Greedy descent with ef = 1 to the node's level, then search each layer with efConstruction and link both ways, trimming lists over the limit | |
| Neighbour choice | The paper's heuristic (Algorithm 4). A candidate is kept only if it is closer to the new node than to every neighbour already kept, so links spread in different directions | |

Why the heuristic mattered here. With plain "closest M" links, a small clustered test set (20 tight clusters in 16 dimensions) gave recall between 0.72 and 0.91 over 5 seeds, because whole clusters ended up linked only to themselves. With the heuristic it was 1.000 on all 5 seeds. The paper says the heuristic "significantly increases performance at high recall and in case of highly clustered data" [9]. Both cases are tests in the suite.

### What I measured on SIFT1M

Same data, machine and answer key as Part A. M = 16, efConstruction = 100, built single-threaded. Index memory 147 MB on top of the 488 MB of vectors.

The build took 4.4 minutes. Exact search takes 21.9 ms per query on this machine.

| efSearch | recall@10 | distances per query | mean ms per query |
|---|---|---|---|
| 32 | 0.887 | 689 | 0.128 |
| 64 | 0.952 | 1,138 | 0.221 |
| 128 | 0.982 | 1,967 | 0.376 |
| 256 | 0.993 | 3,445 | 0.701 |

For 98.2% recall HNSW computed about 2,000 distances per query. Exact search computes 1,000,000. Each HNSW distance costs more than a distance in a straight scan, because the next node is somewhere else in memory and the CPU has to wait for it. Other M and efConstruction settings are in [results-hnsw.md](experiments/VectorSearch.Experiments/results/results-hnsw.md).

## A second dataset

SIFT1M alone isn't enough to call a result general, so I generated a second million-vector set with a different shape. It has 1,000 Gaussian clusters in 128 dimensions, of very uneven size (Zipf weights, the largest 133,914 vectors and the smallest 109), seeded so anyone can rebuild it. 95.3% of each query's true 10 nearest sit in the query's own cluster. It is a model, not text embeddings.

HNSW finds this set much harder than SIFT. At the same build settings (M = 16, efConstruction = 100):

| efSearch | recall@10, SIFT1M | recall@10, clustered |
|---|---|---|
| 10 | 0.687 | 0.193 |
| 64 | 0.952 | 0.511 |
| 512 | 0.997 | 0.857 |

The best setting I tried (M = 32, efConstruction = 200, efSearch 512) reached 0.982. IVF on the same set reaches 0.987 at nlist 1024 by scanning 16.4% of the data.

The data explains it, and I measured that from exact distances alone, with no index involved. For 1,000 queries I took two numbers, using medians ([SIFT1M](experiments/VectorSearch.Experiments/results/difficulty.md), [clustered](experiments/VectorSearch.Experiments/results/difficulty-clustered.md)):

| | SIFT1M | clustered |
|---|---|---|
| Relative contrast (mean distance to random points / distance to the nearest) | 2.69 | 1.49 |
| The same ratio at the 10th nearest | 2.32 | 1.41 |
| Local intrinsic dimension, maximum-likelihood estimate over the 100 nearest | 22.6 | 48.9 |

Relative contrast is the measure He, Kumar and Chang introduced for "how difficult is (approximate) nearest neighbor search in a given data set?" [10]. The intrinsic dimension estimate is Levina and Bickel's, "derived by applying the principle of maximum likelihood to the distances between close neighbors" [11]. On the clustered set the 10th nearest point is only 1.4 times closer than a random point, and the data around a query spreads in about twice as many directions. A graph walk that moves to whichever neighbour is closer gets little help from that. IVF doesn't need the help, because it only has to pick the right cluster and then scan it.

This is a different problem from the one the heuristic fixes. The small test set had tight, well-separated clusters, and the trouble was links that never left a cluster. Here the clusters overlap and are wide, and the trouble is inside them.

In time, HNSW at M = 32, efConstruction = 200, efSearch 512 took 2.57 ms per query for 0.982, after an 18-minute build. IVF at nlist 512, nprobe 64 took 4.2 ms for 0.978, after a build of about 20 seconds. Exact search takes 21.8 ms.

## IVF and HNSW at the same recall

For each recall target, I took the fastest setting from each index's own sweep that reaches it, rebuilt both indexes in one fresh process and timed them side by side. IVF memory includes its own copy of the vectors in list order. HNSW memory is the graph plus one search thread's visited array (3.8 MB), as it reads the shared vectors.

**SIFT1M**

| target | index | setting | recall@10 | distances per query | mean ms | p99 ms | build | memory |
|---|---|---|---|---|---|---|---|---|
| 0.95 | IVF | nlist 512, nprobe 16 | 0.964 | 34,720 | 0.90 | 1.54 | 21 s | 492 MB |
| 0.95 | HNSW | M 16, efC 100, ef 64 | 0.952 | 1,138 | 0.19 | 0.26 | 247 s | 147 MB |
| 0.98 | IVF | nlist 256, nprobe 16 | 0.984 | 66,153 | 1.65 | 2.53 | 11 s | 492 MB |
| 0.98 | HNSW | M 16, efC 100, ef 128 | 0.982 | 1,967 | 0.39 | 0.52 | 261 s | 147 MB |

**Clustered**

| target | index | setting | recall@10 | distances per query | mean ms | p99 ms | build | memory |
|---|---|---|---|---|---|---|---|---|
| 0.95 | IVF | nlist 512, nprobe 64 | 0.978 | 175,091 | 4.54 | 5.56 | 20 s | 492 MB |
| 0.95 | HNSW | M 32, efC 200, ef 256 | 0.959 | 8,122 | 1.47 | 2.52 | 1,097 s | 268 MB |
| 0.98 | IVF | nlist 256, nprobe 64 | 0.990 | 327,433 | 7.94 | 9.20 | 11 s | 492 MB |
| 0.98 | HNSW | M 32, efC 200, ef 512 | 0.982 | 13,952 | 2.60 | 4.03 | 1,097 s | 268 MB |

At the same recall HNSW answered 3 to 5 times faster on both sets, and computed 20 to 34 times fewer distances. Each of its distances costs about 8 to 9 times more than one in a straight scan, which is why the time gap is so much smaller than the work gap. IVF built 10 to 100 times faster. On the clustered set HNSW needed a bigger graph (M = 32) and an 18-minute build to get there. BenchmarkDotNet, as a second check in its own process, reads 0.19 and 0.34 ms for the two SIFT1M HNSW settings and 0.96 ms for IVF at nlist 1024, nprobe 32, close to this program's 0.19, 0.39 and 0.92.

## When the numbers were wrong

Part A's first IVF timings were 8 to 9 times too slow. I worked around it by timing each part in its own process, and wrote down that the cause was not found.

On 10 December it came back after a refactor of the harness that touched no search code. IVF scanning every list took 182 ms on SIFT1M, while exact search did the same work in about 24 ms. A bisect found the commit, and the JIT showed the rest. With .NET's dynamic PGO on, which is the default, the JIT inlined the whole distance function into IVF's scan loop, including the code that only builds error messages. The SIMD loop also kept two range checks for every 8 floats. Moving the throws out of line took IVF's cost per distance from 8.4 times exact search to 2.5 times. Loading with `Vector.LoadUnsafe` after one length check took it to 1.05. These runs aren't in the results files. The remarks in `ChildRunner.cs` keep the 182 and 24 ms, and the remarks in `Distance.cs` keep the cost steps. The distances are bit for bit the same as before. Only the time changed.

The same day a second case showed up. On the clustered set, IVF at nlist 2048 failed the check that a full scan must cost about the same as exact search (25% over, limit 20%). Timing five full scans side by side in one process split the gap. About 12% came from jumping between 2,048 small lists in memory, and about 10% from looking up each vector's id and slicing its row. It also showed something worse. In that process, dynamic PGO had compiled the index's own scan to 1.95 times exact search, while an identical copy with the metric fixed ran at 1.30. The loop read the metric on every vector, which left the JIT a choice it made badly. With one loop per metric it ran at 1.20 to 1.25 with PGO on and 1.19 with PGO off. These timings are kept in the remarks in `ScanOrderCheck.cs`, not in a results file. HNSW has the same pattern. A quick check on 200,000 SIFT vectors, PGO on and off, found it faster with PGO, so I left it. That check isn't in the results files.

The memory part of the gap is real and stays. In the final run a full scan at nlist 2048 cost 27% more than exact search on SIFT1M, and 22% and 26% more at nlist 1024 and 2048 on the clustered set. Those settings fail the check, so the results files leave out their times and keep their recall. Smaller lists cost more per vector to scan.

Three things stay in the code because of this. Every index is timed through one method that warms it up until two batches agree. The IVF run compares its cost per distance with exact search after every setting and stops past 1.6 times, so a wrong harness costs seconds, not hours. And every table of IVF and HNSW results in this page comes from one set of runs on the same laptop.

## What this shows and what it doesn't

- **Shows, Part A.** How much recall each nprobe buys and what share of the data it costs, measured against a known answer key. That IVF over all lists equals exact search. That memory layout changes speed without changing results.
- **Shows, Part B.** Recall against work and time for 6 HNSW build settings, with build time and memory. The heuristic's effect on clustered data (tested). That which index wins depends on the data, and a way to measure why.
- **Doesn't show.** Text embeddings, other hardware, many questions at once, inserts or deletes after the build, memory-mapped indexes, compression (product quantization) or filters. Times come from one laptop. Compare numbers within one results file. Exact search's time depends on .NET's dynamic PGO (21.8 ms here, up to about 60 ms under BenchmarkDotNet). It is only a reference line and doesn't enter the IVF vs HNSW comparison.

## What production would still need

- **Changing data.** No inserts or deletes after the build. The HNSW paper lists "add support for element updates and removal" as future work.
- **Restarts.** The index isn't saved. Every start builds it again, which took about 4.4 minutes for HNSW on SIFT1M here.
- **Memory.** Everything sits in RAM as full 32-bit floats. A billion vectors of 128 would need 512 GB for the vectors alone, before any index.
- **Filters.** No metadata filters, such as searching only one user's documents.
- **More than one machine.** One process holds the whole index. No sharding and no copies.
- **Watching quality.** Recall here is measured against an answer key. A live system has no answer key, so it has to sample queries and check them some other way.

## Run it

```bash
cd dsa/search/vector-search
dotnet test
```

The experiments need SIFT1M, which isn't in this repo. Download `sift.tar.gz` from the TEXMEX page [7] and unpack it. Results are written to `results` next to the built program (`experiments/VectorSearch.Experiments/bin/Release/net10.0/results`); add `--out <folder>` to write them somewhere else. The committed ones are in `experiments/VectorSearch.Experiments/results`.

```bash
# IVF sweep on SIFT1M
dotnet run -c Release --project experiments/VectorSearch.Experiments -- <folder with sift_*.fvecs>

# HNSW sweep on SIFT1M
dotnet run -c Release --project experiments/VectorSearch.Experiments -- <sift folder> --index hnsw

# generate the clustered set, then run either index on it
dotnet run -c Release --project experiments/VectorSearch.Experiments -- <data folder> --part generate
dotnet run -c Release --project experiments/VectorSearch.Experiments -- <data folder> --data clustered
dotnet run -c Release --project experiments/VectorSearch.Experiments -- <data folder> --data clustered --index hnsw

# IVF vs HNSW at the same recall, from the two sweeps' csv files in one folder
dotnet run -c Release --project experiments/VectorSearch.Experiments -- <data folder> [--data clustered] --part compare --sweeps <folder>

# how hard a dataset is (relative contrast, intrinsic dimension), and the IVF scan-order check
dotnet run -c Release --project experiments/VectorSearch.Experiments -- <data folder> [--data clustered] --part difficulty
dotnet run -c Release --project experiments/VectorSearch.Experiments -- <data folder> --data clustered --part scan-order --nlist 2048
```

On my laptop the sweeps took 103 minutes (IVF, SIFT1M), 44 (HNSW, SIFT1M), 116 (IVF, clustered) and 65 (HNSW, clustered). The comparison took 10 and 40.

The BenchmarkDotNet cross-check: `SIFT_DIR=<sift folder> dotnet run -c Release --project benchmarks/VectorSearch.Benchmarks -- --filter '*'`. Quote the `*`, or bash expands it to file names.

Requires .NET 10 SDK.

## Sources

1. Lewis et al. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS 2020. https://arxiv.org/abs/2005.11401
2. Jegou, Douze, Schmid. *Product Quantization for Nearest Neighbor Search.* IEEE TPAMI 2011. https://inria.hal.science/inria-00514462/document
3. FAISS wiki, Faiss indexes: https://github.com/facebookresearch/faiss/wiki/Faiss-indexes
4. FAISS wiki, Faster search: https://github.com/facebookresearch/faiss/wiki/Faster-search
5. pgvector README: https://github.com/pgvector/pgvector
6. FAISS wiki, MetricType and distances: https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances
7. TEXMEX, Datasets for approximate nearest neighbor search (SIFT1M, CC0): http://corpus-texmex.irisa.fr/
8. Qdrant indexing: https://qdrant.tech/documentation/concepts/indexing/ ; Elasticsearch dense vector: https://www.elastic.co/docs/reference/elasticsearch/mapping-reference/dense-vector ; Weaviate vector indexes: https://docs.weaviate.io/weaviate/concepts/vector-index
9. Malkov, Yashunin. *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs.* arXiv 1603.09320 v4, 2018. https://arxiv.org/abs/1603.09320
10. He, Kumar, Chang. *On the Difficulty of Nearest Neighbor Search.* ICML 2012. https://arxiv.org/abs/1206.6411
11. Levina, Bickel. *Maximum Likelihood Estimation of Intrinsic Dimension.* NIPS 2004. https://proceedings.neurips.cc/paper/2004/hash/74934548253bcab8490ebd74afed7031-Abstract.html

*Quotes checked on 2 December 2026 (sources 1 to 8) and 10 December 2026 (sources 9 to 11).*
