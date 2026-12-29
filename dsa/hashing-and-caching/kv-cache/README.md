# KV cache for multi-turn sessions
### Keeping what the GPU already computed, and choosing what to forget

> **A two-part series.**
> **Part A, the memory side. Done.** KV stored in fixed-size blocks, shared between requests with the same prefix, found again by a chained hash, evicted by LRU, ARC or Belady, and moved to slower memory instead of dropped. Replayed on real multi-turn traces.
> **Part B, the scheduler. Done.** Which requests run each step, what happens when memory runs out, and what each choice does to the wait for the first token. Simulated time on the same traces.

**Tracks:** fixed-size block pool with a free list, chained block hashing (each key mixes its parent's), hash map lookup of the longest cached prefix, reference counts, LRU (linked list + hash map), ARC (two lists and two ghost lists), Belady's furthest-next-use rule as the yardstick for the GPU alone, an exclusive CPU tier and a disk tier, a step-by-step scheduler with a token budget, preemption by recompute and by swap
**Code:** `src/KvCache/Blocks/` (pool, hashing, the prefix cache), `src/KvCache/Eviction/` (LRU, ARC, Belady), `src/KvCache/Tiers/` (CPU and disk), `src/KvCache/Scheduling/` (scheduler, cost model, metrics), `src/KvCache/Traces/` and `src/KvCache/Sweep/` (replay, ceiling, sweep). **Tests:** 559, run with `dotnet test`
**Book:** when this topic goes into [From Algorithms to AI Systems](https://leanpub.com/fromalgorithmstoaisystems), the chapter will walk through every choice made here, the alternatives and the numbers behind them.

Built to understand how this works.

---

## The problem

When a model reads a prompt it keeps a key and a value vector for every token in every layer, so it doesn't have to recompute the history at each step. That store is the KV cache, and it's large. The vLLM paper's example puts a single token at "800 KB" and one request at up to "1.6 GB" [1].

Multi-turn sessions and agents make it matter more. Every turn sends the whole conversation again. If the server still holds the KV for the part it has seen, it skips that work. If it doesn't, in vLLM's words, "the prefill node must recompute KV projections for the entire conversation history, including system instructions, prior user requests, tool results, and model-generated responses" [2].

GPU memory is small next to all the sessions a server handles, so something has to be forgotten. Part A asks how much reuse is possible on real traffic, how much each eviction policy actually gets, and what a slower tier below the GPU wins back.

## Part A. What I built

| Step | How |
|---|---|
| Store | A fixed pool of blocks with a free list. A request holds a table of block ids, like pages. The vLLM paper sums it up as "blocks as pages, tokens as bytes, and requests as processes" [1] |
| Name a block | Only full blocks get a key. A key mixes the parent block's key with the block's own tokens, as vLLM does. Its docs say "we hash each kv-cache block by the tokens in the block and the tokens in the prefix before the block" [3]. Equal keys mean equal prefixes |
| Find a prefix | Look up block 0, 1, 2 ... in a hash map and stop at the first miss |
| Share | Reference counts. A block used by a running request is never evicted. A block no one uses stays cached until its slot is needed |
| Evict | Empty blocks are used first. When none is left, a policy picks among the cached, unused blocks. The choices are LRU, ARC [4] and Belady, which evicts what is needed furthest in the future. Belady needs the future, so it serves as a yardstick and can't run in a real server |
| Tiers | An evicted block moves to a CPU tier (4x the GPU), and from there to an unlimited disk tier. A block lives in one tier at a time. A hit below the GPU is loaded back instead of recomputed |
| Replay | Requests run in trace order. Up to W of them are in flight, meaning started and still holding their blocks. The next one starts when its blocks fit next to theirs, counted as if nothing were shared. If they don't fit, the oldest request ends early to make room (an early end). That order never depends on the policy, so every policy sees the same schedule |

A small example, the one in `ThreeTurnExampleTests`. One session, blocks of 4 tokens, a GPU of 6 blocks. Each turn resends the whole conversation.

| Turn | Tokens sent | Full blocks | Found cached | Computed | Partly filled block |
|---|---|---|---|---|---|
| 1 | 10 | 2 | 0 | 2 | 1 (tokens 9 and 10) |
| 2 | 16 | 4 | 2 | 2 | none |
| 3 | 21 | 5 | 4 | 1 | 1 |

Over three turns 11 full blocks are looked up and 6 are found, so 24 of the 44 prompt tokens in full blocks aren't computed again. Turn 2 recomputes tokens 9 and 10, because a partly filled block never gets a key. With a GPU of 5 blocks, turn 3 doesn't fit. Its 4 cached blocks are in use, it needs 2 more, and only 1 is empty.

## The data

The Mooncake FAST'25 traces [5], from the team behind Mooncake [6]. They hold no text. Each request has a timestamp, its input and output lengths, and one id per 512-token block of its input. In the trace README's words, "Identical hash IDs indicate reusable prefix KV cache blocks." The replay uses these ids as keys directly. `BlockHash` (64-bit FNV-1a) is this library's own hash for token blocks, used when the input is tokens.

| Trace | Requests | Full blocks | Unique | Ceiling (reusable blocks) |
|---|---|---|---|---|
| Conversation | 12,031 | 276,491 | 170,899 | 105,592 (38.2%) |
| Tool agent | 23,608 | 386,041 | 159,983 | 226,058 (58.6%) |

The ceiling is what an infinite cache that never evicts would find, with the same lookup rule. Every result below is a share of it. Only full blocks are keys. A partial last block and the output are counted as private blocks.

## Part A. What I measured

> These are counts of blocks found on the GPU, loaded from a lower tier, or recomputed. Nothing is timed. They come out the same on every machine and every run. All 240 cases run in about a minute. Full tables are in [results.md](experiments/KvCache.Experiments/results/results.md), every count in [results.csv](experiments/KvCache.Experiments/results/results.csv). GPU sizes are shares of each trace's unique blocks.

**1. Share of the ceiling found on the GPU** (one request at a time; the last column adds a CPU tier of 4x the GPU, disk not counted)

Conversation

| GPU blocks | LRU | ARC | Belady | LRU, GPU + CPU |
|---|---|---|---|---|
| 1,709 (1%) | 14.2% | 17.5% | 63.5% | 52.9% |
| 3,418 (2%) | 21.0% | 24.0% | 83.1% | 75.5% |
| 8,545 (5%) | 52.9% | 56.1% | 100.0% | 96.4% |
| 17,090 (10%) | 75.5% | 77.1% | 100.0% | 99.1% |
| 42,725 (25%) | 96.4% | 90.7% | 100.0% | 100.0% |

Tool agent

| GPU blocks | LRU | ARC | Belady | LRU, GPU + CPU |
|---|---|---|---|---|
| 1,600 (1%) | 62.6% | 64.1% | 84.9% | 80.9% |
| 3,200 (2%) | 65.8% | 66.8% | 94.0% | 91.5% |
| 7,999 (5%) | 80.9% | 82.3% | 100.0% | 99.7% |
| 15,998 (10%) | 91.5% | 92.1% | 100.0% | 99.9% |
| 39,996 (25%) | 99.7% | 97.4% | 100.0% | 100.0% |

- On a small GPU, LRU leaves most of the possible reuse behind on conversations. It finds 14.2% of the ceiling, where Belady finds 63.5%. On tool agent traffic it does far better, 62.6%.
- ARC beats LRU on small GPUs, by about 3 points on conversation and 1 to 1.5 on tool agent, and falls below it at 25%. My reading is that this traffic rewards recency, and ARC keeps room for blocks seen twice.
- Belady reaches the full ceiling from 5% up. My reading is that at that size the blocks still needed later all fit, and Belady drops the ones that are never used again first.

**2. More requests in flight** (GPU at 1%)

| In flight | Conversation LRU | Conversation Belady | Tool agent LRU | Tool agent Belady |
|---|---|---|---|---|
| 1 | 14.2% | 63.5% | 62.6% | 84.9% |
| 8 | 14.2% | 60.1% | 62.6% | 83.7% |
| 32 | 14.0% | 45.2% | 62.5% | 80.4% |
| 128 | 13.7% | 20.7% | 62.3% | 73.3% |

LRU barely moves, by under a point on either trace. Belady loses most of its lead on conversation and about half of it on tool agent. My reading is that blocks held by running requests can't be evicted, which leaves it less room to keep the right ones. At 128 the small GPU also forces early ends, 11,970 on conversation and 23,480 on tool agent, where nearly every request ends early.

## Part A. How the numbers are checked

- **The control.** One GPU size holds every request at once, 296,813 blocks on conversation and 418,130 on tool agent. Nothing is evicted, so every policy, with or without tiers, must reach the ceiling exactly. It does, on both traces.
- **Every run fails** if any row reuses more than the ceiling, if a cache that evicted nothing misses it, if a case runs twice, or if a Belady row is missing.
- **LRU or ARC beating Belady is reported as a finding.** Belady matched a brute-force search on 300 small test workloads with chained keys. With keys that aren't chained, ARC can beat it, and `OptimalityTests.With_unchained_keys_ARC_can_beat_Belady` pins a case of three requests. A key behind a miss can't hit, and Belady doesn't know that. On these traces no finding came up.
- Equal keys are taken to mean equal prefixes, barring a hash collision.

## Part A. What this shows and what it doesn't

- **The CPU tier's gain here is the gain of a 5x bigger cache.** Moving a block costs nothing in this model, and a block lives in one tier at a time, so the two tiers act as one LRU. On conversation, in all 10 cases where the sweep has both sizes and no early ends, LRU on g plus a CPU tier of 4g gives exactly the hits of LRU on 5g. My reading is that a CPU tier pays off when its memory is larger and cheaper than the GPU's, at a transfer time this model doesn't measure. vLLM's tiered offloading keeps "a proper LRU/ARC cache" in host memory [7].
- **No clock.** Requests keep their trace order, and nothing is timed. When things happen, and who waits, is Part B.
- **One trace source.** Two traces from one source. Other traffic may differ.
- **Belady needs the future.** No server can run it. It shows how much reuse a better policy could still find.

## Part A. What this leaves out from vLLM

Checked against vLLM's source [8].
- Blocks filled by generated tokens are cached too. The traces only have input ids, so output is private here.
- A prompt that hits in full still recomputes its last token, sometimes a whole block. Here every full-block hit counts.
- One hash can map to more than one block, and a null block is reserved. Here one key means one block.
- Hash keys can also include LoRA names, multimodal inputs, a cache salt and prompt embeddings. The trace ids already fold in whatever was hashed.
- vLLM's cache config sets `DEFAULT_BLOCK_SIZE` to 64. This uses 512 because that's what the trace ids are hashed over.
- vLLM keeps one free queue and evicts the cached block at its head even while an empty block waits further back. The sweep uses empty blocks first. `SingleQueueCache` builds vLLM's order and is tested, but isn't in the sweep.

## Part B. The problem

A request doesn't stop needing memory once it starts. Every token it writes adds to its KV, and the server can't know how long the answer will be. So a server can start several requests that fit and still run out of room halfway through.

Say the GPU has 10 blocks and three running requests hold 3 each. One block is free. Now all three need a fourth block. The first one gets it. For the second there is nothing left, so the server has to pause a request and take its blocks.

vLLM calls this preemption, and its docs warn that "preemption and recomputation can adversely affect end-to-end latency" [9].

Part B asks three things.

1. Does a CPU tier under the GPU shorten the wait?
2. Does the eviction policy matter once requests get paused?
3. When a request is paused, is it better to compute its blocks again or to copy them to CPU memory and back?

## Part B. What I built

A scheduler that runs step by step on a simulated clock, in the order vLLM V1 uses [8]. It simulates Llama-3-8B on one A100 with 80 GB, which leaves room for an estimated 952 blocks of 512 tokens.

| Step | How |
|---|---|
| Each step | Running requests go first, then waiting ones in arrival order, up to 2,048 tokens a step and 256 requests at once. These are vLLM's defaults for an A100 API server. A long prompt is read in pieces over several steps |
| Pause by recompute | When a request can't get a block, the latest one to start is paused and goes to the front of the queue. Its full blocks stay cached until someone needs the space. When it returns, it computes whatever is gone. This is vLLM V1's way |
| Pause by swap | The paused request's blocks are copied to CPU memory. When it returns, the ones the GPU has lost are copied back. This is how vLLM V0's swap mode worked, with 4 GiB of space by default [10]. V0 stopped when that space was full. Here the request is recomputed instead, which is my choice. No vLLM release ran swap with the rest of this setup |
| CPU tier | Recompute, with Part A's CPU tier under the GPU (4x its size, no disk). Evicted blocks move there and can be loaded back. Run twice, with the copies down free and with them charged |
| Policies | LRU and ARC from Part A, plus a version of ARC I changed, explained in the results |
| Clock | Each step costs the longer of reading the weights and doing the arithmetic, attention included, plus reading the KV and copying any blocks. The speeds are published figures for A100 servers [11, 12], with two efficiency factors that are assumptions |
| Load | One GPU can't keep up with a trace recorded on a cluster, so I replay it slower. Load 1 is about the fastest this GPU can keep up with. The runs use half of that, that, and twice that. At twice, the queue keeps building and the median wait is over an hour and a half |

A small example, from `SchedulerTests`. Blocks of 4 tokens, a GPU of 4 blocks. Requests A and B each have a 4-token prompt and write 9 tokens.

1. After a few steps each has filled 2 blocks, so the GPU is full.
2. A needs a third block. B started last, so B is paused.
3. B's 2 blocks stay cached, and A takes B's last one.
4. When A finishes, B comes back. It finds its first block and computes 5 tokens, 4 of them for the second time.

## Part B. What I measured

> Times are simulated, on one simulated GPU. They're for comparing rows with each other and don't predict a real server. All waits are for the first token, in seconds, at load 1 and the published speeds unless a line says otherwise. All 1,512 runs are in [scheduler-results.csv](experiments/KvCache.Experiments/results/scheduler-results.csv), and the 72 runs of the swap check in [scheduler-swap-space.csv](experiments/KvCache.Experiments/results/scheduler-swap-space.csv).

**1. A CPU tier helps if its copies are cheap enough** (LRU, whole GPU)

| | Conversation, median | p99 | Tool agent, median | p99 |
|---|---|---|---|---|
| Recompute | 16.4 | 111.0 | 13.0 | 97.0 |
| CPU tier, copies down free | 13.0 | 100.5 | 9.5 | 84.1 |
| CPU tier, copies down charged | 14.7 | 109.0 | 10.7 | 89.5 |

Loading a block back always costs its copy time. Copying evicted blocks down could overlap with other work on a real server, so I ran both ends, free and fully charged.

With LRU and free copies, both waits were shorter in all 126 settings. Fully charged, the median was shorter in 83 of them and the p99 in 74. Every evicted block pays for a copy down, but only the ones loaded back save any work. On conversation, 15 blocks went down for each one that came back with the whole GPU, and 52 with half of it. There the charged tier lost to recompute, 32.2 against 28.5. It also lost on conversation in every setting with the CPU link at half speed or compute at double.

**2. ARC evicts the wrong end of a prompt** (recompute, median)

| | LRU | ARC | ARC, by release |
|---|---|---|---|
| Conversation, whole GPU | 16.4 | 19.4 | 16.0 |
| Conversation, half GPU | 28.5 | 859.3 | 43.2 |
| Tool agent, whole GPU | 13.0 | 14.1 | 12.7 |
| Tool agent, half GPU | 29.2 | 129.7 | 29.8 |

Part A had ARC ahead on small GPUs. Here it falls behind in every setting at loads 1 and 2. At load 0.5 the medians are within about 3% of each other, but ARC's p99 was up to 51% longer. ARC orders blocks by access, so within a list a prompt's first block is evicted before the ones after it. Those are still cached, but they can't be found without it. Part A's ARC has the same order and still came out ahead there. I haven't tested why it costs more here.

Ordering ARC's lists by release, last block first, beat the paper's order in every setting at loads 1 and 2. On conversation with the whole GPU, a paused request recomputed 480 tokens on average instead of 2,684. LRU recomputed 460. With recompute on a smaller GPU, conversation still trails LRU. With 4 GiB of swap, both traces trail it in every setting at loads 1 and 2. I haven't tested why.

**3. Swap depends on whether its space fills** (LRU, whole GPU)

| | Conversation, median | p99 | Tool agent, median | p99 |
|---|---|---|---|---|
| Recompute | 16.4 | 111.0 | 13.0 | 97.0 |
| Swap, 4 GiB | 22.1 | 173.5 | 16.1 | 152.1 |
| Swap, 16 GiB | 105.9 | 583.5 | 13.2 | 109.9 |
| Swap, 64 GiB | 13.8 | 110.3 | 11.6 | 84.5 |

At 64 GiB the space never filled here, and the first token came sooner than with recompute. The slowest 1% of whole requests still took slightly longer, 242 seconds against 236 on conversation. At 4 and 16 GiB the space filled, and swap did worse. With a smaller GPU, 64 GiB still had the shorter median, but the p99 was longer in three of those four cases. At load 2 every size filled, and swap lost on both waits. At load 0.5 the medians were about the same.

I think part of the loss comes from my rule that a request with no swap space is recomputed, but I haven't run it without the rule. 16 GiB does worse than 4 on conversation, and on both traces with a smaller GPU. I haven't measured why. The CPU tier in finding 1 holds 238 GiB, so these sizes don't compare swap with the tier.

## Part B. How the numbers are checked

- **A second scheduler.** A plain, slow version of the scheduler is written separately in the tests. On random workloads, every step and every request's times must match exactly. It covers LRU on the GPU alone, with recompute and with swap.
- **The control.** With room for every block, the scheduler must find exactly Part A's ceiling on both traces. It does, 105,592 and 226,058 blocks.
- **Every run is checked.** The sweep stops if a run breaks a rule, such as a request that never finishes, or more blocks in use than the GPU has.
- **The speeds.** Every setting in the sweep also runs with compute, memory bandwidth or the CPU link halved and doubled, one at a time. The free CPU tier and finding 2 hold at all of them. The charged tier doesn't, as finding 1 says. The swap sizes ran at the published speeds only.

## Part B. What this shows and what it doesn't

- **Simulated time.** No real GPU was timed. The two efficiency factors are assumptions, one of them set to match a published figure [13]. A copy that is charged never overlaps with compute, which overstates its cost.
- **Mostly the wait for the first token.** A pause after that shows up in the later columns of the CSV. With copies down fully charged, the p99 time per output token was shorter than recompute's in only 7 of 126 settings.
- **One model, one GPU, two traces from one source.** The CPU tier has one size, 4x the GPU, which is 238 GiB for the whole GPU.
- **Slower than recorded.** Load 1 is about 11% of the recorded speed on both traces at the published speeds. It is set with LRU, recompute and the whole GPU, and found again for each changed speed. "Keeps up" means that in every quarter of the trace, the median request waits at most twice what it would with almost no queue. The factor of two is my choice.
- **What I changed along the way.** I picked the loads after a short trial, because 4 times the base speed told me nothing that 2 didn't. I added ARC by release after the first full sweep showed ARC falling behind. After a later sweep I found that the clock left out the copies down to the CPU tier and the arithmetic of attention, so I added both and ran everything again.
- **ARC here is the paper's.** Part A's ARC uses that same order, and its results don't include the release version. I haven't checked how vLLM orders its own ARC, so this says nothing about vLLM's.

## What production would still need

- Copies that overlap with compute, and the cost of reading from disk.
- Real timings from a GPU in place of the cost model.
- A hash that can't be made to collide on purpose, keyed per tenant. This uses 64-bit FNV-1a, which is fast and fixed but not safe against an attacker.
- Routing requests to the server that already holds their prefix.
- Memory for the KV itself. Blocks here hold only ids.

## Run it

Run everything from this folder. The traces aren't in this repo. Download them into a folder of your choice (Apache-2.0 repo [5], no separate data licence stated).

```
curl -LO https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces/conversation_trace.jsonl
curl -LO https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces/toolagent_trace.jsonl
```

Then run the tests and the sweeps.

```
dotnet test
dotnet run -c Release --project experiments/KvCache.Experiments -- <data folder>
dotnet run -c Release --project experiments/KvCache.Experiments -- --scheduler <data folder>
dotnet run -c Release --project experiments/KvCache.Experiments -- --scheduler --swap-space <data folder>
```

The first is Part A's sweep, about a minute. The second is Part B's, about 30 minutes on my laptop. The third is the swap check, about a minute.

Part A's results go to `results.csv` and `results.md` in `experiments/KvCache.Experiments/results/`. `--out <dir>` writes them elsewhere. `--quick` runs one GPU size (5% of unique blocks) plus the room-for-all control, at window 8, and writes `results-quick.csv` and `.md`. Part B writes `scheduler-results` and `scheduler-swap-space` files the same way, and its `--quick` runs the published speeds on the whole GPU.

## Sources

1. Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023. https://arxiv.org/abs/2309.06180
2. vLLM blog, *Improve TTFT for Multi-Turn Agentic Workloads with Bi-Directional KV Transfer in vLLM*, October 12, 2026. https://vllm.ai/blog/2026-10-12-bidirectional-kvxfer-multiturn-agentic-workload
3. vLLM docs, *Automatic Prefix Caching*. https://docs.vllm.ai/en/latest/design/prefix_caching.html
4. Megiddo and Modha, *ARC: A Self-Tuning, Low Overhead Replacement Cache*, USENIX FAST 2003. https://www.usenix.org/legacy/events/fast03/tech/full_papers/megiddo/megiddo.pdf
5. Mooncake FAST'25 traces. https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release/traces
6. Qin et al., *Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving*. https://arxiv.org/abs/2407.00079
7. vLLM blog, *Tiered KV Cache Offloading in vLLM*, September 10, 2026. https://vllm.ai/blog/2026-09-10-tiered-kv-offloading
8. vLLM source, `vllm/v1/core/` and `vllm/config/cache.py`, main branch, read 2026-12-15 to 2026-12-26, with the server defaults in `vllm/engine/arg_utils.py`. https://github.com/vllm-project/vllm
9. vLLM docs, *Optimization and Tuning*, read 2026-12-28. https://docs.vllm.ai/en/latest/configuration/optimization.html
10. vLLM source, release v0.6.3. https://github.com/vllm-project/vllm/tree/v0.6.3
11. NVIDIA A100 datasheet. https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf
12. Gao et al., *CachedAttention*, for the CPU to GPU copy speed. https://arxiv.org/abs/2403.19708
13. Agrawal et al., *Sarathi-Serve*. https://arxiv.org/abs/2403.02310
