# Roadmap

A living plan. Problems are built in roughly this order, and the order changes as I learn what's most useful. That's why they go by name, not by number.

**Status** is one of: Done, Next, Planned.

**December 2026 update.** I checked every planned problem against what engineers are working on now and rewrote the list. A problem stays only if it's live today, a shipping system or spec shows it, and it has an algorithm at its core that can be built, tested and measured. The old algorithms are still here. What changed is the problems they're applied to. The problems that came out are listed at the end, each with the reason.

**Next up:** Agent memory.

**How the two halves connect:** each DSA problem builds a component that a system design uses. By the time a design is written, its hardest parts already exist here as tested code. The **Used in** column shows the link.

> Real-world uses are only named in a problem's own README, after the problem is built and every claim is checked against a public source.

---

## Data structures and algorithms

| Problem | Patterns | Used in | Status |
|---|---|---|---|
| [Agent plan executor](dsa/graphs/agent-plan-executor/) | Topological sort, cycle detection, DP on a DAG, bounded concurrency | Agent platform | Done |
| [Prefix-cache radix tree](dsa/trees-and-tries/prefix-cache-radix-tree/) | Radix tree / trie, LRU, reference counting | Inference serving | Done |
| [Learning path from a pile of docs](dsa/graphs/learning-path-from-docs/) | SCC (Tarjan, Kosaraju), condensation DAG, topological sort | Enterprise RAG | Done |
| [Per-tenant rate limiter](dsa/concurrency/per-tenant-rate-limiter/) | Hashing, token bucket, a lock per customer | AI gateway | Done |
| [Dynamic batcher: send at max size *or* max wait](dsa/concurrency/dynamic-batcher/) | Bounded channels, timers, back-pressure | Inference serving | Done |
| [Top-k and top-p sampling](dsa/heaps/top-k-top-p-sampling/) | Heaps, quickselect, numerically stable softmax | Inference serving | Done |
| [Fewest GPUs that meet the SLO](dsa/search/fewest-gpus-for-slo/) | Binary search on the answer | Inference serving | Done |
| [Vector search, Part A: from brute force to IVF](dsa/search/vector-search/) | Heaps, k-means, recall vs latency | Embedding pipeline | Done |
| [Vector search, Part B: HNSW](dsa/search/vector-search/) | Layered graphs, greedy search, priority queues | Embedding pipeline | Done |
| [KV cache for multi-turn sessions, Part A: the block manager](dsa/hashing-and-caching/kv-cache/) | Free list, block table, reference counts, chained hashing, LRU vs ARC eviction, memory tiers | Inference serving | Done |
| [KV cache for multi-turn sessions, Part B: the scheduler](dsa/hashing-and-caching/kv-cache/) | Continuous batching, token budgets, greedy admission, pre-emption by recompute and swap | Inference serving | Done |
| Agent memory: what to keep between sessions, how to find it, what to forget | To be chosen after I check how current systems do it | Agent platform | Next |
| Route each request to the replica that holds its prefix | Longest prefix match, consistent hashing with bounded loads, power of two choices | Inference serving | Planned |
| Fit an agent's context: budget, compaction, tool search | Prefix sums, binary search, knapsack DP vs greedy, eviction policy, BM25 | Agent platform | Planned |
| Stateless tool protocol: retries, cancellation, cursors | State machines, idempotency keys with expiry, backoff with jitter, opaque cursors | Agent platform | Planned |
| Structured output: constrained decoding and streaming JSON | Regex to NFA to DFA, pushdown stack, vocabulary trie, bitsets, incremental parsing | Agent platform | Planned |
| Speculative decoding: draft, verify, accept | Rejection sampling, suffix matching, tree search, expected value | Inference serving | Planned |
| Vector search, Part C: quantization with rescoring | Bit packing, Hamming distance with popcount, random rotation, oversample then rescore, k-means codebooks | Embedding pipeline | Planned |
| Token quotas: estimate, reconcile, nest | Token bucket vs sliding window, hierarchical counters, AIMD | AI gateway | Planned |
| Detect an agent stuck in a loop | Hashing, windowed counters, cycle detection | Agent platform | Planned |
| Balance experts across GPUs | Greedy bin packing, heaps, balanced partitioning | Inference serving | Planned |
| Near-duplicate detection at ingestion | Shingles, MinHash, locality-sensitive hashing, union-find | Embedding pipeline | Planned |

---

## System design

| Design | Core questions | Built from | Status |
|---|---|---|---|
| **Inference serving:** LLM inference with cache-aware routing | Prefix-cache reuse vs load balance, batching, KV-cache memory, autoscaling, cost per token | Prefix-cache radix tree, dynamic batcher, sampling, fewest GPUs, KV cache block manager and scheduler, prefix routing, speculative decoding, expert balancing | Planned |
| **AI gateway** for LLM APIs | Quotas, routing and fallback across models and regions, streaming, cost metering, abuse | Rate limiter, token quotas | Planned |
| **Enterprise RAG** over 100k documents | Ingestion DAG, hybrid retrieval, permissions, freshness, grounding, evaluation | Learning path from docs, vector search, near-duplicate detection, fitting the context | Planned |
| **Agent platform** | Plans as DAGs, durable execution, tool sandboxing, human approval steps, prompt injection | Agent plan executor, fitting the context, stateless tool protocol, structured output, stuck-agent detection | Planned |
| **Agentic recruiting** | Matching people to online accounts, untrusted web content, fairness, compliance | Agent plan executor, near-duplicate detection | Planned |
| **Evaluation platform** for LLMs | Golden sets, LLM-as-judge, gating releases, drift | nothing yet | Planned |
| **Semantic cache at scale** | Hit rate vs correctness, invalidation, tenant isolation | Vector search | Planned |
| **Real-time voice agent** | Latency budget, barge-in, streaming at every stage | nothing yet | Planned |
| **Content safety pipeline** | Layered classifiers, latency, false positives, appeals | nothing yet | Planned |
| **Adapter serving:** multi-tenant fine-tuning | LoRA adapter swapping, isolation, scheduling | Balancing experts across GPUs | Planned |
| **Coding assistant** backend | Context retrieval from a codebase, latency, privacy | Fitting the context, structured output | Planned |
| **Embedding pipeline** and vector store | Backfills, re-embedding on model change, index build, dedup | Vector search (IVF, HNSW, quantization), near-duplicate detection | Planned |

---

## Taken out in December 2026

| Problem | Why it came out |
|---|---|
| Merge ranked results from N shards | Rank fusion and shard merging are mature practice. The new retrieval work is agentic search, which has no settled algorithm yet |
| Semantic cache, and single-flight with it | Close to the edge. The vendors that ship semantic caches warn they can return wrong answers, and the threshold problem is still open research |
| Session affinity with consistent hashing and bounded loads | Folded into prefix routing, where it's the baseline |
| Pack the context window | Folded into fitting an agent's context |
| Continuous-batching scheduler | Folded into the KV cache problem as Part B |
| Place models on GPUs | Replaced by balancing experts across GPUs, where bin packing is used today |
| Parse tool-call JSON while it streams | Folded into structured output |
| Token streaming with back-pressure and cancellation | Folded into the KV cache scheduler, where a cancelled request has to free its memory |
| Circuit breaker, retries with jitter, hedged requests | A well-known pattern for years. Retry rules for today's error types are part of token quotas |
| Resolve duplicate profiles | Union-find is covered by near-duplicate detection |
| Beam search decoding | Rarely used in chat models today |
| Sliding-window token usage per tenant | Folded into token quotas |
| Attention with a KV cache, from scratch | The KV memory maths is part of the KV cache problem |
| Live p50/p99 latency | Serving systems export histograms now |
