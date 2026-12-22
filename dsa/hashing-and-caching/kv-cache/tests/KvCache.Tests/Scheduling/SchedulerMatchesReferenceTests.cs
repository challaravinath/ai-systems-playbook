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
    private static List<(long Arrival, ulong[] Keys, int Prompt, int Output)> Workload(int seed, int count, bool small, int maxGapMs)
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
                keys[k] = parent = parent * 4 + 1 + (ulong)rng.Next(3);
            list.Add((t, keys, prompt, output));
        }
        return list;
    }

    [Theory]
    [InlineData(1, 7, 20, 3, true, 2, false)]
    [InlineData(2, 7, 20, 3, true, 5, false)]
    [InlineData(3, 64, 24, 8, false, 10, false)]
    [InlineData(4, 200, 60, 16, false, 3, false)]
    [InlineData(5, 400, 400, 64, false, 1, false)]
    [InlineData(6, 64, 24, 8, false, 200, false)]
    // Chunked prefill, with budgets well below the longest prompts (23 tokens) so prompts are split.
    [InlineData(1, 7, 6, 3, true, 2, true)]
    [InlineData(2, 7, 6, 3, true, 5, true)]
    [InlineData(3, 64, 9, 8, false, 10, true)]
    [InlineData(4, 200, 13, 16, false, 3, true)]
    [InlineData(5, 400, 16, 64, false, 1, true)]
    [InlineData(6, 64, 7, 8, false, 200, true)]
    public async Task Every_step_and_every_request_match_the_reference(
        int seed, int capacity, int budget, int maxRunning, bool small, int maxGapMs, bool chunked)
    {
        var work = Workload(seed, 400, small, maxGapMs);

        var steps = new List<StepRecord>();
        var cache = new PrefixCache(capacity, Bs, new LruPolicy());
        var scheduler = new Scheduler(cache, Cost, new SchedulerOptions(budget, maxRunning, chunked)) { OnStep = steps.Add };
        var requests = work.Select((w, i) => SimRequest.From(i,
            new TraceRequest(w.Arrival, w.Keys, w.Prompt - w.Keys.Length * Bs + w.Output, w.Prompt, w.Output), Bs)).ToList();
        // A broken loop fails here with a TimeoutException instead of hanging the test run.
        await Task.Run(() => scheduler.Run(requests)).WaitAsync(TimeSpan.FromSeconds(30));

        var reference = new ReferenceScheduler(capacity, Bs, Cost, budget, maxRunning, chunked);
        var jobs = reference.Run(work.Select((w, i) => new ReferenceScheduler.Job
        {
            Id = i, Arrival = w.Arrival, Keys = w.Keys.ToList(), Prompt = w.Prompt, Output = w.Output,
        }).ToList());

        Assert.Equal(reference.Steps.Count, steps.Count);
        for (int i = 0; i < steps.Count; i++)
        {
            var e = reference.Steps[i];
            var g = steps[i];
            Assert.Equal(
                (e.Start, e.End, e.Batched, e.Context, e.Copies, e.Running, e.Waiting, e.Waited),
                (g.StartMs, g.EndMs, g.BatchedTokens, g.ContextTokens, g.BlocksCopied, g.Running, g.Waiting, g.WaitedForBlocks));
        }
        for (int i = 0; i < requests.Count; i++)
        {
            Assert.Equal(
                (jobs[i].First, jobs[i].Finish, jobs[i].Generated),
                (requests[i].FirstTokenMs, requests[i].FinishMs, requests[i].GeneratedTokens));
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
        if (capacity == 7)
            Assert.True(steps.Sum(s => s.WaitedForBlocks) > 5 && cache.Stats.Evictions > 50,
                $"{steps.Sum(s => s.WaitedForBlocks)} waits, {cache.Stats.Evictions} evictions");
    }
}
