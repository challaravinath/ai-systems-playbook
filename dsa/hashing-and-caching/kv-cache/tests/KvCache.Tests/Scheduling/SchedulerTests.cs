using KvCache.Blocks;
using KvCache.Eviction;
using KvCache.Scheduling;
using KvCache.Tiers;
using KvCache.Traces;

namespace KvCache.Tests.Scheduling;

public class SchedulerTests
{
    private const int Bs = 4;
    private static readonly CostModel Cost = new(ModelProfile.Llama3_8B, HardwareProfile.A100Sxm80GB);

    private static SimRequest Req(long id, long arrivalMs, int input, int output, params ulong[] keys) =>
        SimRequest.From(id, new TraceRequest(arrivalMs, keys, input - keys.Length * Bs + output, input, output), Bs);

    private static PrefixCache Gpu(int capacity) => new(capacity, Bs, new LruPolicy());

    private static (Scheduler Scheduler, List<StepRecord> Steps) Make(
        IGrowableBlockManager cache, int budget = 100, int maxRunning = 16, bool chunked = false)
    {
        var steps = new List<StepRecord>();
        var scheduler = new Scheduler(cache, Cost, new SchedulerOptions(budget, maxRunning, chunked)) { OnStep = steps.Add };
        return (scheduler, steps);
    }

    private static double Ms(int tokens, long context, int copies = 0) => Cost.StepMs(tokens, context, copies, Bs);

    // A broken loop fails here in seconds instead of hanging the test run.
    private static void RunWithin(Scheduler scheduler, List<SimRequest> requests) =>
        Assert.True(Task.Run(() => scheduler.Run(requests)).Wait(TimeSpan.FromSeconds(20)), "the run hung");

    [Fact]
    public void A_lone_request_reads_its_prompt_in_one_step_then_writes_one_token_per_step()
    {
        var cache = Gpu(16);
        var (scheduler, steps) = Make(cache);
        var r = Req(0, 0, input: 10, output: 3, 1, 2);

        scheduler.Run([r]);

        double t1 = Ms(10, 0), t2 = t1 + Ms(1, 10), t3 = t2 + Ms(1, 11);
        Assert.Equal(t1, r.FirstTokenMs!.Value, 9);
        Assert.Equal(t3, r.FinishMs!.Value, 9);
        Assert.Equal([10, 1, 1], steps.Select(s => s.BatchedTokens));
        Assert.Equal((RequestState.Finished, 3, 12), (r.State, r.GeneratedTokens, r.ComputedTokens));
        Assert.Equal(0, cache.Blocks.Held);
        Assert.True(cache.Contains(1) && cache.Contains(2));
    }

    [Fact]
    public void The_clock_jumps_to_the_next_arrival_when_nothing_is_running()
    {
        var (scheduler, steps) = Make(Gpu(16));
        var a = Req(0, 0, 4, 1, 1);
        var b = Req(1, 5_000, 4, 1, 9);

        scheduler.Run([a, b]);

        Assert.Equal(5_000, steps[1].StartMs);
        Assert.Equal(5_000 + Ms(4, 0), b.FirstTokenMs!.Value, 9);
    }

    [Fact]
    public void Running_requests_go_first_and_waiting_ones_are_admitted_in_order_without_skipping()
    {
        var (scheduler, steps) = Make(Gpu(32), budget: 12);
        var r0 = Req(0, 0, 10, 3, 1, 2);
        var r1 = Req(1, 0, 5, 1, 7);
        var r2 = Req(2, 0, 1, 1);

        RunWithin(scheduler, [r0, r1, r2]);

        // Step 1 reads r0's 10 tokens; r1 needs 5 of the 2 left and r2, though it would fit, waits behind it.
        // Step 2 is r0's decode (1), then r1 (5), then r2 (1).
        Assert.Equal([10, 7], steps.Take(2).Select(s => s.BatchedTokens));
        Assert.Equal(steps[0].EndMs, r0.FirstTokenMs!.Value, 9);
        Assert.Equal(steps[1].EndMs, r1.FirstTokenMs!.Value, 9);
        Assert.Equal(steps[1].EndMs, r2.FirstTokenMs!.Value, 9);
    }

    [Fact]
    public void No_more_than_the_running_limit_run_at_once()
    {
        var (scheduler, steps) = Make(Gpu(32), budget: 100, maxRunning: 2);
        var requests = Enumerable.Range(0, 4).Select(i => Req(i, 0, 4, 2, (ulong)(10 + i))).ToList();

        scheduler.Run(requests);

        Assert.All(steps, s => Assert.True(s.Running <= 2));
        Assert.Equal([8, 2, 8, 2], steps.Select(s => s.BatchedTokens));
    }

    [Fact]
    public void A_cached_prefix_is_not_computed_again_but_its_kv_is_read()
    {
        var (scheduler, steps) = Make(Gpu(32));
        var first = Req(0, 0, 10, 1, 1, 2);
        var second = Req(1, 1_000, 10, 1, 1, 2);

        scheduler.Run([first, second]);

        // Two cached blocks (8 tokens) leave the 2-token tail to compute, reading the 8 cached tokens' KV.
        Assert.Equal(2, steps[1].BatchedTokens);
        Assert.Equal(8, steps[1].ContextTokens);
        Assert.Equal(1_000 + Ms(2, 8), second.FirstTokenMs!.Value, 9);
    }

    [Fact]
    public void A_prompt_found_whole_in_the_cache_computes_its_last_block_again()
    {
        // vLLM: "When all tokens hit the cache, we must recompute the last token to obtain logits", and its
        // block alignment makes that the whole last block.
        var (scheduler, steps) = Make(Gpu(32));
        scheduler.Run([Req(0, 0, 8, 1, 1, 2), Req(1, 1_000, 8, 1, 1, 2)]);

        Assert.Equal((Bs, 4L), (steps[1].BatchedTokens, steps[1].ContextTokens));
    }

    [Fact]
    public void A_prompt_found_whole_in_a_lower_tier_loads_all_but_its_last_block()
    {
        // GPU of 2: the second request's two blocks evict keys 2 and 1 to the CPU.
        var cache = new TieredCache(2, Bs, new LruPolicy(), cpuCapacity: 8);
        var (scheduler, steps) = Make(cache);
        scheduler.Run([Req(0, 0, 8, 1, 1, 2), Req(1, 1_000, 8, 1, 5, 6), Req(2, 2_000, 8, 1, 1, 2)]);

        var last = steps[^1];
        Assert.Equal((Bs, 4L, 1), (last.BatchedTokens, last.ContextTokens, last.BlocksCopied));
        Assert.Equal(1, cache.Tiers.LoadedFromCpu);
        Assert.True(cache.OnCpu(2), "the last block's copy stays where it is");
    }

    [Fact]
    public void A_running_request_waits_for_a_block_and_resumes_when_another_finishes()
    {
        // 3 blocks. a needs 2 in all (4 + 5 - 1 tokens), b needs 2 (4 + 2 - 1). After both prompts, a takes the
        // last free block and b waits until a finishes.
        var (scheduler, steps) = Make(Gpu(3));
        var a = Req(0, 0, 4, 5, 1);
        var b = Req(1, 0, 4, 2, 2);

        RunWithin(scheduler, [a, b]);

        Assert.Equal([8, 1, 1, 1, 1, 1], steps.Select(s => s.BatchedTokens));
        Assert.Equal([0, 1, 1, 1, 1, 0], steps.Select(s => s.WaitedForBlocks));
        Assert.Equal(steps[0].EndMs, b.FirstTokenMs!.Value, 9);
        Assert.Equal(steps[^1].EndMs, b.FinishMs!.Value, 9);
        Assert.True(a.FinishMs < b.FinishMs);
    }

    [Fact]
    public void Blocks_loaded_from_the_cpu_tier_cost_copy_time_but_no_token_budget()
    {
        // A GPU of 3 blocks. Keys 1 and 2 are kept after the first request, key 5 after the second, and the third
        // request's two blocks evict 2 and then 1 to the CPU. The last request finds both there.
        var cache = new TieredCache(3, Bs, new LruPolicy(), cpuCapacity: 8);
        var (scheduler, steps) = Make(cache, budget: 8);
        var first = Req(0, 0, 8, 1, 1, 2);
        var small = Req(1, 1_000, 4, 1, 5);
        var other = Req(2, 2_000, 8, 1, 6, 7);
        var again = Req(3, 3_000, 9, 1, 1, 2);

        scheduler.Run([first, small, other, again]);

        // Only the 1-token tail is computed, inside a budget of 8 that the 9-token prompt couldn't fit. The 2
        // blocks are copied up and their 8 tokens of KV are read.
        var last = steps[^1];
        Assert.Equal((1, 8L, 2), (last.BatchedTokens, last.ContextTokens, last.BlocksCopied));
        Assert.Equal(3_000 + Ms(1, 8, copies: 2), again.FirstTokenMs!.Value, 9);
        Assert.Equal(2, cache.Tiers.LoadedFromCpu);
    }

    [Fact]
    public void With_chunked_prefill_a_long_prompt_is_read_over_several_steps_holding_blocks_only_for_what_is_computed()
    {
        var cache = Gpu(8);
        var held = new List<int>();
        var steps = new List<StepRecord>();
        var scheduler = new Scheduler(cache, Cost, new SchedulerOptions(4, 16, chunkedPrefill: true))
        {
            OnStep = s => { steps.Add(s); held.Add(cache.Blocks.Held); },
        };
        var a = Req(0, 0, input: 10, output: 1, 1, 2);

        RunWithin(scheduler, [a]);

        Assert.Equal([4, 4, 2], steps.Select(s => s.BatchedTokens));
        Assert.Equal([0L, 4L, 8L], steps.Select(s => s.ContextTokens));
        Assert.Equal([1, 2, 3], held);
        Assert.Equal(Ms(4, 0) + Ms(4, 4) + Ms(2, 8), a.FirstTokenMs!.Value, 9);
        Assert.Equal(a.FirstTokenMs, a.FinishMs);
        Assert.True(cache.Contains(1) && cache.Contains(2));
    }

    [Fact]
    public void With_chunked_prefill_a_prompt_chunk_takes_what_the_running_requests_leave()
    {
        // Budget 4. a's 2-token prompt and the first 2 of b's 8 share step 0. Then a writes one token a step and b
        // takes the other 3 each step.
        var (scheduler, steps) = Make(Gpu(16), budget: 4, chunked: true);
        var a = Req(0, 0, 2, 3);
        var b = Req(1, 0, 8, 1, 1, 2);

        RunWithin(scheduler, [a, b]);

        Assert.Equal([4, 4, 4], steps.Select(s => s.BatchedTokens));
        Assert.Equal([0L, 4L, 8L], steps.Select(s => s.ContextTokens));
        Assert.Equal(steps[0].EndMs, a.FirstTokenMs!.Value, 9);
        Assert.Equal(steps[2].EndMs, a.FinishMs!.Value, 9);
        Assert.Equal(steps[2].EndMs, b.FirstTokenMs!.Value, 9);
    }

    [Fact]
    public void With_chunked_prefill_every_loadable_block_is_loaded_in_the_first_step()
    {
        // GPU of 4. Keys 1, 2 and 3 are pushed down to the CPU by a 4-block request. Then a 15-token prompt on
        // those keys, with a budget of 2, loads all 3 at its start (vLLM loads only then) and computes 2 tokens,
        // then 1 more.
        var cache = new TieredCache(4, Bs, new LruPolicy(), cpuCapacity: 8);
        cache.TryAdmit(100, [1, 2, 3], 0);
        cache.Release(100);
        cache.TryAdmit(101, [5, 6, 7, 8], 0);
        cache.Release(101);
        Assert.True(cache.OnCpu(1) && cache.OnCpu(2) && cache.OnCpu(3));
        var (scheduler, steps) = Make(cache, budget: 2, chunked: true);
        var r = Req(0, 0, 15, 1, 1, 2, 3);

        RunWithin(scheduler, [r]);

        Assert.Equal(3L, cache.Tiers.LoadedFromCpu);
        Assert.Equal((2, 12L, 3), (steps[0].BatchedTokens, steps[0].ContextTokens, steps[0].BlocksCopied));
        Assert.Equal((1, 14L, 0), (steps[1].BatchedTokens, steps[1].ContextTokens, steps[1].BlocksCopied));
        Assert.Equal(Ms(2, 12, 3) + Ms(1, 14), r.FirstTokenMs!.Value, 9);
    }

    [Fact]
    public void No_new_request_starts_in_a_step_where_a_running_one_waited_for_blocks()
    {
        // GPU of 4, budget 8. Step 0, the hog's 5-token prompt takes 2 blocks and a's first 3 tokens take 1. In
        // steps 1 and 2, a's next 7 tokens need 2 more blocks with 1 free, so a waits. c needs 1 token and 1 block,
        // both free, but must not start. The hog finishes in step 2, a grows in step 3 and finishes in step 4,
        // when c starts.
        var (scheduler, steps) = Make(Gpu(4), budget: 8, chunked: true);
        var hog = Req(0, 0, 5, 3, 1);
        var a = Req(1, 0, 12, 1, 3, 4, 5);
        var c = Req(2, 0, 1, 1);

        RunWithin(scheduler, [hog, a, c]);

        Assert.Equal([8, 1, 1, 8, 2], steps.Select(s => s.BatchedTokens));
        Assert.Equal([0, 1, 1, 0, 0], steps.Select(s => s.WaitedForBlocks));
        Assert.Equal(steps[4].EndMs, c.FirstTokenMs!.Value, 9);
    }

    [Fact]
    public void Without_pre_emption_a_run_where_no_request_can_move_stops_with_an_error()
    {
        // Each prompt fills a block; growing past it needs a second block that the other request holds.
        var (scheduler, _) = Make(Gpu(2));
        var a = Req(0, 0, 4, 9, 1);
        var b = Req(1, 0, 4, 9, 2);

        var e = Assert.Throws<InvalidOperationException>(() => scheduler.Run([a, b]));
        Assert.Contains("no request can make progress", e.Message);
    }

    [Theory]
    [InlineData(1, 6, 3, false)]
    [InlineData(2, 40, 8, false)]
    [InlineData(3, 200, 64, false)]
    [InlineData(1, 6, 3, true)]
    [InlineData(2, 9, 8, true)]
    [InlineData(3, 200, 64, true)]
    public void Every_step_keeps_the_rules_and_every_request_finishes(int seed, int budget, int maxRunning, bool chunked)
    {
        // Without chunking every prompt must fit the budget; with it, prompts may be far longer.
        CheckRun(seed, capacity: 4_000, budget, maxRunning, chunked, maxPrompt: chunked ? 23 : budget, maxOutput: 6, maxGapMs: 40, minHits: 50);
    }

    /// <summary>
    /// A small GPU where running requests really wait for blocks. With at most 3 running and each request needing
    /// at most 3 blocks (a prompt of up to 8 tokens and up to 5 output tokens hold at most 12), 7 blocks can never
    /// stall, since a stall would need every running request holding fewer than 3 blocks and none free.
    /// </summary>
    [Theory]
    [InlineData(4, false)]
    [InlineData(5, false)]
    [InlineData(4, true)]
    [InlineData(5, true)]
    public void On_a_small_gpu_requests_wait_for_blocks_and_still_all_finish(int seed, bool chunked)
    {
        var (cache, steps) = CheckRun(seed, capacity: 7, budget: chunked ? 6 : 20, maxRunning: 3, chunked, maxPrompt: 8, maxOutput: 5, maxGapMs: 2, minHits: 5);
        // Observed for seeds 4 and 5, 14 and 13 waits and 117 and 115 evictions, and with chunking (budget 6) 7 and
        // 10 waits and 114 and 112 evictions.
        int waits = steps.Sum(s => s.WaitedForBlocks);
        Assert.True(waits > 5, $"only {waits} waits");
        Assert.True(cache.Stats.Evictions > 50, $"only {cache.Stats.Evictions} evictions");
    }

    /// <summary>300 random requests with shared prefixes; every step and every request is checked.</summary>
    private static (PrefixCache Cache, List<StepRecord> Steps) CheckRun(
        int seed, int capacity, int budget, int maxRunning, bool chunked, int maxPrompt, int maxOutput, int maxGapMs, int minHits)
    {
        var rng = new Random(seed);
        var cache = Gpu(capacity);
        var steps = new List<StepRecord>();
        var held = new List<int>();
        var scheduler = new Scheduler(cache, Cost, new SchedulerOptions(budget, maxRunning, chunked))
        {
            OnStep = s => { steps.Add(s); held.Add(cache.Blocks.Held); },
        };
        long t = 0;
        var requests = Enumerable.Range(0, 300).Select(i =>
        {
            t += rng.Next(0, maxGapMs);
            int full = rng.Next(0, Math.Min(5, maxPrompt / Bs) + 1);
            int input = Math.Max(1, full * Bs + rng.Next(0, Math.Min(Bs, maxPrompt - full * Bs + 1)));
            var keys = Enumerable.Range(0, input / Bs).Select(k => (ulong)(1 + rng.Next(3) * 10 + k)).ToArray();
            return Req(i, t, input, 1 + rng.Next(maxOutput), keys);
        }).ToList();

        RunWithin(scheduler, requests);

        Assert.All(steps, s =>
        {
            Assert.InRange(s.BatchedTokens, 0, budget);
            Assert.InRange(s.Running, 0, maxRunning);
            Assert.True(s.EndMs >= s.StartMs);
        });
        Assert.True(steps.Zip(steps.Skip(1)).All(p => p.Second.StartMs >= p.First.EndMs));
        Assert.All(requests, r =>
        {
            Assert.Equal(RequestState.Finished, r.State);
            Assert.Equal(r.OutputTokens, r.GeneratedTokens);
            Assert.True(r.FirstTokenMs > r.ArrivalMs && r.FinishMs >= r.FirstTokenMs);
        });
        Assert.All(held, h => Assert.InRange(h, 0, cache.Capacity));
        Assert.Equal(0, cache.Blocks.Held);
        Assert.Equal(300, cache.Stats.Admitted);
        Assert.True(cache.Stats.HitBlocks > minHits, $"only {cache.Stats.HitBlocks} hit blocks");
        return (cache, steps);
    }

    [Fact]
    public void Bad_setup_throws()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new SchedulerOptions(0, 4, chunkedPrefill: true));
        Assert.Throws<ArgumentOutOfRangeException>(() => new SchedulerOptions(8, 0, chunkedPrefill: true));
        Assert.Throws<ArgumentNullException>(() => new Scheduler(null!, Cost, new SchedulerOptions(8, 4, chunkedPrefill: false)));

        var (scheduler, _) = Make(Gpu(8));
        Assert.Throws<ArgumentException>(() => scheduler.Run([Req(0, 10, 4, 1, 1), Req(1, 5, 4, 1, 2)]));
        var wrongSize = SimRequest.From(0, new TraceRequest(0, [1UL], 1, 8, 1), blockSize: 8);
        Assert.Throws<ArgumentException>(() => Make(Gpu(8)).Scheduler.Run([wrongSize]));
    }
}
