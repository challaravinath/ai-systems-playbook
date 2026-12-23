using KvCache.Blocks;
using KvCache.Eviction;
using KvCache.Scheduling;
using KvCache.Traces;

namespace KvCache.Tests.Scheduling;

/// <summary>
/// Random workloads run through Scheduler on a PrefixCache with LRU, and through the plain ReferenceScheduler on
/// the plain ReferenceCache. Every step and every request's times must match exactly.
/// </summary>
public class SchedulerMatchesReferenceTests
{
    private const int Bs = 4;
    private static readonly CostModel Cost = new(ModelProfile.Llama3_8B, HardwareProfile.A100Sxm80GB);

    /// <summary>
    /// Requests are paths down a small tree of keys (sessions sharing prefixes), with up to 3 blocks each when
    /// <paramref name="small"/> so a 7-block GPU with 3 running can't stall, and larger ones otherwise.
    /// </summary>
    private static List<(long Arrival, ulong[] Keys, int Prompt, int Output)> Workload(int seed, int count, bool small, int maxGapMs, int branches = 3)
    {
        var rng = new Random(seed);
        var list = new List<(long, ulong[], int, int)>();
        long t = 0;
        for (int i = 0; i < count; i++)
        {
            t += rng.Next(0, maxGapMs);
            int full = rng.Next(0, small ? 3 : 6);
            int prompt = Math.Max(1, full * Bs + (small && full == 2 ? 0 : rng.Next(0, Bs)));
            int output = 1 + rng.Next(small ? 5 : 12);
            var keys = new ulong[prompt / Bs];
            ulong parent = 0;
            for (int k = 0; k < keys.Length; k++)
                keys[k] = parent = parent * 4 + 1 + (ulong)rng.Next(branches);
            list.Add((t, keys, prompt, output));
        }
        return list;
    }

    [Theory]
    [InlineData(1, 7, 20, 3, true, 2, false, false)]
    [InlineData(2, 7, 20, 3, true, 5, false, false)]
    [InlineData(3, 64, 24, 8, false, 10, false, false)]
    [InlineData(4, 200, 60, 16, false, 3, false, false)]
    [InlineData(5, 400, 400, 64, false, 1, false, false)]
    [InlineData(6, 64, 24, 8, false, 200, false, false)]
    // Chunked prefill, with budgets well below the longest prompts (23 tokens) so prompts are split.
    [InlineData(1, 7, 6, 3, true, 2, true, false)]
    [InlineData(2, 7, 6, 3, true, 5, true, false)]
    [InlineData(3, 64, 9, 8, false, 10, true, false)]
    [InlineData(4, 200, 13, 16, false, 3, true, false)]
    [InlineData(5, 400, 16, 64, false, 1, true, false)]
    [InlineData(6, 64, 7, 8, false, 200, true, false)]
    // Recompute pre-emption, with and without chunking, on GPUs small enough that requests are pre-empted often.
    [InlineData(1, 5, 20, 3, true, 2, false, true)]
    [InlineData(2, 5, 20, 3, true, 5, false, true)]
    [InlineData(1, 5, 6, 3, true, 2, true, true)]
    [InlineData(2, 5, 6, 3, true, 5, true, true)]
    // Without chunking the budget must hold a whole returning request: prompts up to 23 and outputs up to 12.
    [InlineData(3, 10, 34, 8, false, 10, false, true)]
    [InlineData(6, 10, 7, 8, false, 200, true, true)]
    public Task Every_step_and_every_request_match_the_reference(
        int seed, int capacity, int budget, int maxRunning, bool small, int maxGapMs, bool chunked, bool recompute) =>
        Compare(seed, capacity, budget, maxRunning, small, maxGapMs, chunked, recompute ? PreemptionMode.Recompute : PreemptionMode.None, 0);

    /// <summary>
    /// Swap, with swap space small enough that some victims fall back to recompute. Every step, copies included, and
    /// every request must match.
    /// </summary>
    [Theory]
    [InlineData(1, 5, 20, 3, true, 2, false, 3)]
    [InlineData(2, 5, 20, 3, true, 5, false, 2)]
    [InlineData(1, 5, 6, 3, true, 2, true, 3)]
    [InlineData(2, 5, 6, 3, true, 5, true, 2)]
    [InlineData(3, 10, 34, 8, false, 10, false, 8)]
    [InlineData(6, 10, 7, 8, false, 200, true, 8)]
    // At most 2 running, so a swapped request can also be held back by the running limit.
    [InlineData(4, 4, 4, 2, true, 1, true, 2)]
    [InlineData(5, 4, 20, 2, true, 1, false, 2)]
    public Task With_swap_every_step_and_every_request_match_the_reference(
        int seed, int capacity, int budget, int maxRunning, bool small, int maxGapMs, bool chunked, int swapBlocks) =>
        Compare(seed, capacity, budget, maxRunning, small, maxGapMs, chunked, PreemptionMode.Swap, swapBlocks);

    /// <summary>
    /// Swap where every prompt follows one key chain, with chunked prefill. A request swapped out partway through its
    /// prompt can then find more of it on the GPU when it returns, computed meanwhile by another request.
    /// </summary>
    [Theory]
    [InlineData(7, 10, 5, 8, false, 3, 8)]
    [InlineData(8, 10, 7, 8, false, 3, 8)]
    public Task With_swap_and_one_shared_prompt_chain_every_step_matches_the_reference(
        int seed, int capacity, int budget, int maxRunning, bool small, int maxGapMs, int swapBlocks) =>
        Compare(seed, capacity, budget, maxRunning, small, maxGapMs, chunked: true, PreemptionMode.Swap, swapBlocks, branches: 1);

    private static async Task Compare(
        int seed, int capacity, int budget, int maxRunning, bool small, int maxGapMs, bool chunked, PreemptionMode mode, int swapBlocks,
        int branches = 3)
    {
        bool recompute = mode != PreemptionMode.None;
        var work = Workload(seed, 400, small, maxGapMs, branches);

        var steps = new List<StepRecord>();
        var cache = new PrefixCache(capacity, Bs, new LruPolicy());
        var scheduler = new Scheduler(cache, Cost, new SchedulerOptions(budget, maxRunning, chunked, mode, swapBlocks)) { OnStep = steps.Add };
        var requests = work.Select((w, i) => SimRequest.From(i,
            new TraceRequest(w.Arrival, w.Keys, w.Prompt - w.Keys.Length * Bs + w.Output, w.Prompt, w.Output), Bs)).ToList();
        // A broken loop fails here with a TimeoutException instead of hanging the test run.
        await Task.Run(() => scheduler.Run(requests)).WaitAsync(TimeSpan.FromSeconds(30));

        // With recompute each request's keys run on past its prompt, as the scheduler makes them.
        var reference = new ReferenceScheduler(capacity, Bs, Cost, budget, maxRunning, chunked, mode, swapBlocks);
        var jobs = reference.Run(work.Select((w, i) => new ReferenceScheduler.Job
        {
            Id = i, Arrival = w.Arrival, Prompt = w.Prompt, Output = w.Output,
            Keys = recompute ? requests[i].BlockKeys(requests[i].MostFullBlocks).ToList() : w.Keys.ToList(),
        }).ToList());

        Assert.Equal(reference.Steps.Count, steps.Count);
        for (int i = 0; i < steps.Count; i++)
        {
            var e = reference.Steps[i];
            var g = steps[i];
            Assert.Equal(
                (e.Start, e.End, e.Batched, e.Context, e.Copies, e.Running, e.Waiting, e.Waited, e.Preempted, e.SwappedOut, e.SwappedIn),
                (g.StartMs, g.EndMs, g.BatchedTokens, g.ContextTokens, g.BlocksCopied, g.Running, g.Waiting, g.WaitedForBlocks, g.Preempted,
                    g.SwappedOut, g.SwappedIn));
        }
        for (int i = 0; i < requests.Count; i++)
        {
            Assert.Equal(
                (jobs[i].First, jobs[i].Finish, jobs[i].Generated, jobs[i].Preemptions, jobs[i].SwapOuts),
                (requests[i].FirstTokenMs, requests[i].FinishMs, requests[i].GeneratedTokens, requests[i].Preemptions, requests[i].SwapOuts));
        }

        // The workloads reach the paths that matter. Hits always, waits and evictions on the small GPUs, the clock
        // jumping over idle time when arrivals are sparse, and with chunking, many prompts longer than the budget.
        // Observed on the 7-block GPU, 14 and 15 waits without chunking and 6 and 16 with it, 161 to 182
        // evictions; 123 to 264 prompts longer than the budget in the chunked cases; 211 and 197 idle jumps.
        Assert.True(cache.Stats.HitBlocks > 100, $"only {cache.Stats.HitBlocks} hits");
        if (chunked && budget < 23)
        {
            int split = work.Count(w => w.Prompt > budget);
            Assert.True(split > 50, $"only {split} prompts longer than the budget");
        }
        if (maxGapMs >= 100)
        {
            int jumps = steps.Zip(steps.Skip(1)).Count(p => p.Second.StartMs > p.First.EndMs);
            Assert.True(jumps > 20, $"only {jumps} idle jumps");
        }
        // No hit may land on a block vLLM would not have cached yet (see EarlyHits). The step order makes this hold:
        // a chunk stops partway through a block only when the budget is spent, and lookups come after every running
        // request has been served in full.
        Assert.Equal(0, reference.EarlyHits);
        int preempted = steps.Sum(s => s.Preempted);
        if (mode == PreemptionMode.Swap)
        {
            int swappedOut = steps.Sum(s => s.SwappedOut);
            // Observed 52 to 213 swapped out per row and 2 to 56 recomputed for want of swap space. Resuming ahead of
            // what was swapped out is rare here (0 to 1 per row); a hand-worked test in SchedulerTests pins it.
            Assert.True(swappedOut > 40, $"only {swappedOut} swapped out");
            Assert.True(preempted - swappedOut > 1, $"only {preempted - swappedOut} recomputed");
        }
        else if (recompute)
        {
            // Observed 55 to 163 pre-emptions per row, and 2 to 39 output blocks found again by a returning request
            // (LRU evicts a victim's deepest blocks, its output blocks, first, so few survive on these small GPUs).
            Assert.True(preempted > 40, $"only {preempted} pre-emptions");
            Assert.True(reference.OutputBlockHits > 1, $"only {reference.OutputBlockHits} output blocks found again");
        }
        else
            Assert.Equal(0, preempted);
        if (capacity == 7 && !recompute)
            Assert.True(steps.Sum(s => s.WaitedForBlocks) > 5 && cache.Stats.Evictions > 50,
                $"{steps.Sum(s => s.WaitedForBlocks)} waits, {cache.Stats.Evictions} evictions");
    }
}
