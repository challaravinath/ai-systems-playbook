# KV cache for multi-turn sessions

**Part A: paging and prefix reuse.** In progress.
**Part B: continuous batching under a memory budget.** Planned.

Learning code, built to understand how this works. It isn't production code.

When a model reads a prompt it keeps a key and a value vector for every token in every layer, so it doesn't have to recompute the history at each step. That store is the KV cache, and it's large. The vLLM paper measured "800 KB" per token for a 13B model, and up to "1.6 GB" for one request [1].

Agent sessions make it harder. Every turn sends the whole conversation again, and most of it is a prefix the server has already seen. If the server still holds that prefix's KV, it skips the work. If it doesn't, it recomputes all of it.

Part A builds the memory side:
- storing KV in fixed-size blocks;
- sharing blocks between requests with the same prefix;
- finding a prefix we already hold;
- choosing what to evict;
- moving evicted blocks to slower memory instead of dropping them.

Part A replays real multi-turn traces and counts what each choice saves.

The full write-up comes when Part A is done.

## References

1. Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023. https://arxiv.org/abs/2309.06180
