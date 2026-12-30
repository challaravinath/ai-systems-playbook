# AI Systems Playbook

**Data structures, algorithms and system design, worked through the way real AI systems use them.**

Underneath every AI system are old, well-understood ideas: graphs, heaps, hashing, dynamic programming, concurrency. An agent running its plan is a topological sort. A prompt cache can be a radix tree with LRU eviction. Packing retrieved chunks into a context window is a knapsack problem.

This playbook takes one real AI problem at a time and works it through properly: why the problem exists, where the algorithm shows up in real systems (with sources), how to solve it and why it's correct, what breaks at scale, and C# code with tests that run.

**Why this exists.** I build this to understand how AI systems actually work underneath, one piece at a time, and I share what I learn along the way. Each topic goes deep on one piece, with tests that run and sources or measurements behind its claims. <ins>It isn't a guide to building a whole AI system.</ins> A production service also needs things like saving state, handling failure, security, monitoring and scale. They are left out here because they aren't part of the problem each topic solves, and each topic's README lists them in its section What production would still need.

[![tests](../../actions/workflows/test.yml/badge.svg)](../../actions/workflows/test.yml)

---

## What every problem contains

1. **The problem**, stated plainly, with hints you can expand, so you can try it first.
2. **Where it runs in the real world:** which systems use this algorithm, for what, with links to their docs or papers.
3. **The questions that shape the design**, and how each answer changes it.
4. **The mental model:** the one idea that carries the solution.
5. **From brute force to optimal**, with complexity, and the trade-offs between designs.
6. **Invariants:** the properties that make the solution correct.
7. **C# code with tests that run**, each test named after the behaviour it protects.
8. **Going further:** what real systems need next (scale, durability, distribution) and how to get there.
9. **From working code to production:** observability, failure, security.
10. **Common mistakes**, and why each one hurts.

---

## Contents

### Data structures and algorithms

| Problem | Patterns | Real-world anchor | Status |
|---|---|---|---|
| [Agent plan executor](dsa/graphs/agent-plan-executor/) | Topological sort, cycle detection, DP on a DAG, bounded concurrency, cancellation | PyTorch autograd, LangGraph, Durable Functions, Temporal, Airflow, Bazel | Done, 48 tests |
| [Prefix-cache radix tree](dsa/trees-and-tries/prefix-cache-radix-tree/) | Trie, radix tree, LRU eviction over leaves with a min-heap, reference counting | SGLang RadixAttention, vLLM prefix caching, NVIDIA Dynamo, provider prompt caching | Done, 26 tests |
| [Learning path from a pile of docs](dsa/graphs/learning-path-from-docs/) | Strongly connected components (Tarjan, Kosaraju), condensation DAG, topological sort with a stable tie-break | CMake target dependencies, LLVM SCC iterator | Done, 65 tests |
| [Fewest GPUs that meet the SLO](dsa/search/fewest-gpus-for-slo/) | Binary search on the answer, doubling search, monotone checks | Azure LLM inference trace, Splitwise SLO, Triton Perf Analyzer `--binary-search` | Done, 78 tests |
| [Per-tenant rate limiter](dsa/concurrency/per-tenant-rate-limiter/) | Token bucket with lazy refill, a hash map of buckets per customer, a lock per customer | Claude API rate limits, Azure OpenAI quotas, .NET `TokenBucketRateLimiter`, Azure LLM inference trace | Done, 31 tests |
| [Top-k and top-p sampling](dsa/heaps/top-k-top-p-sampling/) | Size-k min-heap, heapify and pop, quickselect, stable softmax | vLLM sampler order, Hugging Face top-k / top-p warpers, nucleus sampling paper | Done, 67 tests |
| [Dynamic batcher](dsa/concurrency/dynamic-batcher/) | Bounded channel, one reader loop, a completion slot per caller, a frozen dictionary of models | Triton dynamic batcher, Hugging Face TEI, Clipper, NVIDIA BERT batch timings, Azure LLM inference trace | Done, 59 tests |
| [Vector search](dsa/search/vector-search/) | Part A, IVF: k-means, inverted lists, size-k heap, recall vs exact search. Part B, HNSW: layered graph, greedy search, neighbour selection heuristic | RAG paper (MIPS over a FAISS index), FAISS IVF, pgvector ivfflat and hnsw, HNSW paper, SIFT1M | Parts A and B done, 145 tests |
| [KV cache for multi-turn sessions](dsa/hashing-and-caching/kv-cache/) | Part A, the block manager: chained block hashing, reference counts, LRU and ARC eviction, Belady as the yardstick, CPU and disk tiers. Part B, the scheduler: a token budget per step, preemption by recompute or swap, a simulated clock | vLLM prefix caching, scheduler and swap, the ARC paper, Mooncake traces | Parts A and B done, 559 tests |

### System design

Full designs of AI systems, from the architecture down to failure modes, evaluation and responsible AI. *Coming soon.*

---

## Repository structure

```
ai-systems-playbook/
├── README.md                 this page
├── ROADMAP.md                the full plan
├── .github/workflows/        runs every test on each push
└── dsa/                      one folder per pattern, one folder per problem
    ├── concurrency/
    │   ├── per-tenant-rate-limiter/
    │   └── dynamic-batcher/
    ├── graphs/
    │   ├── agent-plan-executor/
    │   └── learning-path-from-docs/
    ├── hashing-and-caching/
    │   └── kv-cache/             Part A: blocks and eviction, Part B: the scheduler
    ├── heaps/
    │   └── top-k-top-p-sampling/
    ├── search/
    │   ├── fewest-gpus-for-slo/
    │   └── vector-search/        Part A: IVF, Part B: HNSW
    └── trees-and-tries/
        └── prefix-cache-radix-tree/
```

Every problem folder has the same shape. The dynamic batcher, for example:

```
dynamic-batcher/
├── README.md                     the problem, what I built, what I measured
├── DynamicBatching.slnx          the solution file
├── src/DynamicBatching/          the code
│   ├── DynamicBatcher.cs         the queue and the batching loop
│   ├── ModelBatchers.cs          one batcher per model
│   ├── BatchOptions.cs           batch size, wait time, queue size
│   └── QueueFullException.cs
├── tests/DynamicBatching.Tests/  the tests, on a fake clock
└── experiments/                  the simulated GPU runs and the real-clock check
    └── results/                  the tables the README quotes
```

Some folders also have `demo/`, which runs the code on a real trace or example, or `benchmarks/`, which times it with BenchmarkDotNet. The code in `src/` uses only the .NET base library. The tests and benchmarks use xUnit and BenchmarkDotNet from NuGet.

---

## Book

If you want more depth, From Algorithms to AI Systems (https://leanpub.com/fromalgorithmstoaisystems) takes each problem here further. It shows where the algorithm fits in real systems, traces it by hand, explains why each design choice beat the alternatives, and covers what reviews caught after the code first worked. The code in this repo stays free.

It's an ebook (PDF), published as it grows, and buyers get every new chapter as an update at no extra cost.

---

## Posts

I write one LinkedIn post a week about a problem in this repo. Each post links to its folder here, and each folder is listed below with its post.

| Post | Problem |
|---|---|
| [Agent loops vs agent plans](https://lnkd.in/p/dKuhFZhE) | [Agent plan executor](dsa/graphs/agent-plan-executor/) |
| [Prefix caching in LLM serving](https://lnkd.in/p/dp9yJrcK) | [Prefix-cache radix tree](dsa/trees-and-tries/prefix-cache-radix-tree/) |
| [Ordering docs that depend on each other](https://lnkd.in/p/dmkKHdxM) | [Learning path from a pile of docs](dsa/graphs/learning-path-from-docs/) |
| [Sizing an LLM endpoint with binary search](https://lnkd.in/p/dHHmqYjJ) | [Fewest GPUs that meet the SLO](dsa/search/fewest-gpus-for-slo/) |
| [Per-customer rate limits for an LLM API](https://lnkd.in/p/d75dfh3m) | [Per-tenant rate limiter](dsa/concurrency/per-tenant-rate-limiter/) |
| [How the serving engine picks each token](https://lnkd.in/p/dg4Kt4Ma) | [Top-k and top-p sampling](dsa/heaps/top-k-top-p-sampling/) |
| [How long a model server should wait to batch](https://lnkd.in/p/ddWAQSAJ) | [Dynamic batcher](dsa/concurrency/dynamic-batcher/) |
| [How much of your data a RAG search reads](https://lnkd.in/p/dxyKir5E) | [Vector search, Part A: IVF](dsa/search/vector-search/) |
| [IVF or HNSW at the same recall](https://lnkd.in/p/dvwat3SP) | [Vector search, Part B: HNSW](dsa/search/vector-search/) |
| [What a KV cache keeps and what it forgets](https://lnkd.in/p/d_PVtVr5) | [KV cache, Part A: the block manager](dsa/hashing-and-caching/kv-cache/) |
| [What a CPU tier is worth once copies cost time](https://lnkd.in/p/d9xDVwdc) | [KV cache, Part B: the scheduler](dsa/hashing-and-caching/kv-cache/) |

---

## Roadmap

**Up next:** *Agent memory*, what an agent keeps between sessions, how it finds it again and what it forgets.

In December 2026 I checked the plan against what engineers are working on now and rewrote it. The full plan, 22 problems and 12 system designs, is in **[ROADMAP.md](ROADMAP.md)**, along with what came out and why. Each DSA problem builds a component that a later design uses. The rate limiter and token quotas become parts of the AI gateway. The radix tree, the batcher and the KV cache become parts of inference serving.

Problems are grouped by pattern, and each group is a folder under `dsa/`:

| Group | Patterns | Example AI problems |
|---|---|---|
| Graphs and DAGs | Topological sort, SCC, union-find, graph search | Agent plan execution (done), document prerequisite graphs (done), tool-call loop detection |
| Trees and tries | Trie, radix tree, tree search | Prefix-cache radix tree with LRU (done), routing by longest prefix, vocabulary tries for constrained decoding |
| Heaps and top-K | Heaps, top-k selection | Top-k / top-p sampling (done), rescoring quantized search results |
| Hashing and caching | LRU and ARC, chained block hashes, consistent hashing, MinHash | KV cache blocks and eviction (done), prefix routing, near-duplicate detection |
| Search | kNN, IVF/HNSW, quantization, binary search on the answer | Vector search (Part A, IVF: done; Part B, HNSW: done; Part C, quantization), the fewest GPUs that meet an SLO (done) |
| DP and strings | Knapsack, prefix sums | Fitting an agent's context |
| Optimisation | Greedy, bin packing, scheduling | Balancing experts across GPUs, continuous batching (done, in the KV cache) |
| Concurrency | Token buckets, locks, channels, cancellation | Per-tenant rate limiter (done), dynamic batcher (done), token quotas, a stateless tool protocol |
| Streaming and parsing | State machines, automata, incremental parsers | Constrained decoding, parsing tool-call JSON as it arrives |
| ML from scratch | Numerically stable maths, sampling | Softmax, k-means, speculative decoding acceptance |

---

## Run it

Requires the [.NET 10 SDK](https://dotnet.microsoft.com/download).

Each problem folder has its own solution and tests. For example:

```bash
cd dsa/graphs/agent-plan-executor
dotnet test
```

---

## A note on sources

Company examples come from public documentation, papers and engineering posts, linked in each problem. Internal systems change over time; describe them as *"publicly described as..."*. The designs here are original work, not any company's internal system.

## License

Code: [MIT](LICENSE). Written content and diagrams: [CC BY 4.0](LICENSE-content)
