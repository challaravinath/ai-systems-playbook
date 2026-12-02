# Vector Search
### Finding the nearest vectors without checking all of them

> **A two-part series.**
> **Part A: IVF** (this page, done): k-means groups the vectors into lists, and a search looks only in the nearest few.
> **Part B: HNSW** (next): a graph index, built on the same SIFT1M data and compared with IVF at the same recall (time, memory, build time).

**Tracks:** k-means clustering, inverted lists built with a counting sort, size-k heap, SIMD distance (`Vector<T>`), recall measured against exact search
**Code:** `src/VectorSearch/Shared/` (distances, exact search, the heap), `src/VectorSearch/Ivf/` (k-means, the IVF index). **Tests:** 45, run with `dotnet test`
**Book:** this topic will become a chapter of [From Algorithms to AI Systems](https://leanpub.com/fromalgorithmstoaisystems), with the step-by-step walkthrough and the design decisions.

I'll keep this page focused on the implementation, the measurements and the assumptions behind them.

---

## The problem

A RAG system turns the question into a vector and needs the stored chunks whose vectors are closest to it. The original RAG paper says it plainly: "For query x, we use Maximum Inner Product Search (MIPS) to find the top-K documents" [1].

Checking every vector gives the exact answer, but the work grows with the data: 1,000,000 vectors of 128 numbers is 128 million multiply-adds for every question. An index skips most of them, and pays for it by sometimes missing the true nearest one. The question is how much it skips and how much it misses.

## Where this runs

Two places in a RAG pipeline:

- **Ingest (once):** chunk → embed → **build the index** (here: k-means, then the lists).
- **Retrieve (every question):** embed the question → **search the index** → the nearest chunk ids → their text goes to the LLM.

Real systems ship this as a setting, not code you write. pgvector: "An IVFFlat index divides vectors into lists, and then searches a subset of those lists that are closest to the query vector" [5], set with `WITH (lists = 100)` when the index is built and `SET ivfflat.probes = 10` at query time. This repo builds what sits behind those two numbers.

I chose IVF first because it is easier to understand and reason about. It is essentially k-means and a heap. When it misses a result, we can investigate why. With HNSW (Part B), I want to see how a graph-based approach behaves on the same data.

For context, HNSW is the index Qdrant, Elasticsearch and Weaviate document for their vector search [8].

## The example

Seven chunks of a leave-and-pay policy, with made-up 2-number vectors so it can be followed by hand. A, B, C are about leave; D, E, F about pay; G ("unused leave is paid out with the last salary of the year") mentions both, so it sits between the groups.

![The seven-point example: two lists, the query nearer the pay list, the true nearest G in the other list](images/seven-point-example.svg)

- k-means makes two lists: leave {A, B, C, G} and pay {D, E, F}.
- The question "Do I get paid for leave I didn't use?" lands at (5.5, 5.5), nearer the pay centroid (16.1 vs 24.5).
- **nprobe 1** scans only the pay list and returns D: the wrong chunk. **nprobe 2** scans both and finds G.

That is IVF's one way to fail, in FAISS's words: "The failure case appears when the cell of the nearest neighbor of a given query is not selected" [3]. Every number above is a test (`SevenPointExample...`).

## What I built

| Step | How | Cost |
|---|---|---|
| Distance | Squared L2 or dot product, 8 floats at a time with `Vector<T>`; a plain loop kept as the test oracle | O(d) |
| Exact search | Score every vector, keep the best k in a heap whose root is the worst kept so far | O(n·d) |
| k-means | k-means++ start, then assign and average, at most 20 rounds | O(rounds · n · nlist · d) |
| Build the lists | Each vector into its nearest centroid's list (the inverted file from Jégou et al. [2]); one array ordered list by list (counting sort) | O(n · nlist · d) to assign, O(n) to place |
| Search | Rank the centroids, scan only the nprobe nearest lists, same heap | O(nlist·d + scanned·d) |

A few choices worth knowing:

- **Ties go to the lower id**, so every search returns one exact list and the tests can compare item by item. With all lists scanned, IVF returns exactly what exact search returns (tested), as FAISS says: "Setting nprobe = nlist gives the same result as the brute-force search (but slower)" [4].
- **For this implementation, I require unit-length vectors when using dot product.** The lists are filled and chosen by L2 distance to the centroids, and on unit-length vectors L2 and dot product rank the same (FAISS: ‖x − y‖² = 2 − 2⟨x, y⟩ for normalized vectors [6]). So the list a query probes is chosen by the same rule that filled it, whichever metric scores the vectors inside.
- **An empty cluster takes the vector farthest from its own centroid.** This is how I chose to handle empty clusters in this implementation. It is not a requirement of k-means. An empty list is a wasted centroid; moving it to the worst-served vector puts it where it helps most, and it can only lower the total k-means cost.
- **Lists sit contiguously in one array.** It costs a copy of the data, and the measurement below shows why it's worth it.

## What I measured

> **Measured** on SIFT1M [7]: 1,000,000 base vectors of 128 numbers, 100,000 for training k-means, 10,000 queries with their true nearest neighbours. SIFT vectors describe images, not text: the shape of the trade-off carries over, the exact numbers belong to this data. One laptop (Intel Core Ultra 5 225U, .NET 10), one question at a time, pinned to a fast core. Recall@10 counts how many of the true 10 nearest each search returns, by id, over all 10,000 queries.

**1. Recall vs the share of data scanned** (nlist 1024; other nlist values in [results.md](experiments/VectorSearch.Experiments/results/results.md))

| nprobe | recall@10 | share of data scanned |
|---|---|---|
| 8 | 0.845 | 0.91% |
| 16 | 0.933 | 1.80% |
| 32 | 0.978 | 3.51% |
| 64 | 0.995 | 6.82% |
| 128 | 0.999 | 13.2% |

Scanning 3.5% of the data finds 97.8% of the true neighbours. Time follows the share scanned almost one to one.

**2. Time, cross-checked with BenchmarkDotNet:** exact search 26.0 ms per question; IVF at nlist 1024, nprobe 32 (recall 0.978) **1.19 ms, about 22× faster**. My own sweep agrees with BenchmarkDotNet within 1 to 5% on the IVF settings.

**3. Memory layout matters.** The same lists stored as ids pointing back into the data return identical results but are **about 3.3 to 3.7× slower** than lists kept in one block.

Before trusting the performance numbers, I needed to make sure I was measuring the right thing. Scanning every list does the same work as exact search, so it must take about the same time. That check exposed a problem in the benchmark harness that made the initial IVF timings 8–9× slower than they should have been. BenchmarkDotNet also showed that my sweep was reporting exact-search times 27% higher. Both issues have been corrected in the results presented above.

## What this shows and what it doesn't

- **Shows:** how much recall each nprobe buys and what share of the data it costs, measured against a known answer key; that IVF over all lists equals exact search; that memory layout changes speed without changing results.
- **Doesn't show:** text embeddings, other hardware, many questions at once, or p95/p99 latency. Absolute times drift between runs on this laptop by up to about 25%; compare numbers within one run.
- **Not covered yet:** HNSW (Part B), compression (product quantization), filters, adding or deleting vectors after the build.

## Run it

```bash
cd dsa/search/vector-search
dotnet test
```

The experiments need SIFT1M, which isn't in this repo. Download `sift.tar.gz` from the TEXMEX page [7], unpack it, then:

```bash
dotnet run -c Release --project experiments/VectorSearch.Experiments -- <folder with sift_*.fvecs>
```

The full sweep took about 94 minutes on my laptop. The BenchmarkDotNet cross-check: set `SIFT_DIR` to the same folder, then `dotnet run -c Release --project benchmarks/VectorSearch.Benchmarks -- --filter *`.

Requires .NET 10 SDK.

## Sources

1. Lewis et al. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS 2020. https://arxiv.org/abs/2005.11401
2. Jégou, Douze, Schmid. *Product Quantization for Nearest Neighbor Search.* IEEE TPAMI 2011. https://inria.hal.science/inria-00514462/document
3. FAISS wiki, Faiss indexes: https://github.com/facebookresearch/faiss/wiki/Faiss-indexes
4. FAISS wiki, Faster search: https://github.com/facebookresearch/faiss/wiki/Faster-search
5. pgvector README: https://github.com/pgvector/pgvector
6. FAISS wiki, MetricType and distances: https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances
7. TEXMEX, Datasets for approximate nearest neighbor search (SIFT1M, CC0): http://corpus-texmex.irisa.fr/
8. Qdrant indexing: https://qdrant.tech/documentation/concepts/indexing/ ; Elasticsearch dense vector: https://www.elastic.co/docs/reference/elasticsearch/mapping-reference/dense-vector ; Weaviate vector indexes: https://docs.weaviate.io/weaviate/concepts/vector-index

*Quotes checked on 2 December 2026.*
