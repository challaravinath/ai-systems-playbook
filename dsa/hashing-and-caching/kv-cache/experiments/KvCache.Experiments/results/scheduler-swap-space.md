# KV cache Part B swap space check

Run 2026-12-28 14:56 +05:30. Microsoft Windows 10.0.26300, .NET 10.0.12.
72 runs in 00:58:15, up to 2 side by side.

Llama-3-8B on one simulated A100 80GB: 952 blocks of 512 tokens estimated to fit beside the weights.
vLLM's A100 API-server defaults: budget 2048 tokens a step, at most 256 running, chunked prefill on;
swap runs use 4, 16, 64 GiB of swap space (V0's default is 4); the swap_blocks column has it in blocks.
Each trace is replayed slower than recorded (one GPU can't serve a cluster's trace): times are simulated, on one
simulated GPU, and are never comparable with the system the trace was recorded on.

- conversation: 12031 requests. Control with room for every block: 105592 hits against Part A's bound of 105592, 0 evictions.
- toolagent: 23608 requests. Control with room for every block: 226058 hits against Part A's bound of 226058, 0 evictions.

Every run kept the rules.
