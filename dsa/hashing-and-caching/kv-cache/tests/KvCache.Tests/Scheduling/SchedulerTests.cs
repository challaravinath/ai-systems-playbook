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
        IGrowableBlockManager cache, int budget = 100, int maxRunning = 16, bool chunked = false,
        PreemptionMode preemption = PreemptionMode.None, int swapBlocks = 0, bool chargeMovesDown = false)
    {
        var steps = new List<StepRecord>();
        var options = new SchedulerOptions(budget, maxRunning, chunked, preemption, swapBlocks, chargeMovesDown);
        var scheduler = new Scheduler(cache, Cost, options) { OnStep = steps.Add };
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
    public void A_step_pays_for_attention_over_everything_before_its_new_tokens()
    {
        // The first request leaves blocks 1 to 100 cached (400 tokens). The second finds them and computes 400 more in
        // chunks of 300 and 100, then writes one more token.
        ulong[] cached = [.. Enumerable.Range(1, 100).Select(k => (ulong)k)];
        ulong[] longer = [.. cached, .. Enumerable.Range(1_001, 100).Select(k => (ulong)k)];
        var (scheduler, steps) = Make(Gpu(400), budget: 300, chunked: true);

        scheduler.Run([Req(0, 0, 400, 1, cached), Req(1, 100_000, 800, 2, longer)]);

        Assert.Equal([300, 100, 300, 100, 1], steps.Select(s => s.BatchedTokens));
        // 300 x 301 / 2; then 100 x 300 + 100 x 101 / 2; 300 x 400 + 45,150; 100 x 700 + 5,050; 800 + 1.
        Assert.Equal([45_150L, 35_050, 165_150, 75_050, 801], steps.Select(s => s.AttentionPairs));
        Assert.Equal(Cost.StepMs(300, 400, 0, Bs, 165_150), steps[2].EndMs - steps[2].StartMs, 6);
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
        var requests = new List<SimRequest> { Req(0, 0, 8, 1, 1, 2), Req(1, 1_000, 8, 1, 5, 6), Req(2, 2_000, 8, 1, 1, 2) };
        scheduler.Run(requests);

        var last = steps[^1];
        Assert.Equal((Bs, 4L, 1), (last.BatchedTokens, last.ContextTokens, last.BlocksCopied));
        Assert.Equal(1, cache.Tiers.LoadedFromCpu);
        // A block loaded from below isn't computed, so it counts as found.
        Assert.Equal([0, 0, Bs], requests.Select(r => r.FoundAtFirstStart!.Value));
        Assert.True(cache.OnCpu(2), "the last block's copy stays where it is");
    }

    [Fact]
    public void A_request_records_the_prompt_it_found_when_it_first_started()
    {
        // b shares a's two blocks and has one of its own; c finds all of a's prompt, so its last block is computed.
        var cache = Gpu(16);
        var (scheduler, _) = Make(cache);
        var a = Req(0, 0, 8, 1, 1, 2);
        var b = Req(1, 1_000, 14, 1, 1, 2, 3);
        var c = Req(2, 2_000, 8, 1, 1, 2);

        scheduler.Run([a, b, c]);

        Assert.Equal((0, 2 * Bs, Bs), (a.FoundAtFirstStart, b.FoundAtFirstStart, c.FoundAtFirstStart));
        // With nothing pre-empted, every GPU hit is a first start's.
        Assert.Equal(cache.Stats.HitBlocks * Bs, (long)(a.FoundAtFirstStart + b.FoundAtFirstStart + c.FoundAtFirstStart)!.Value);
    }

    [Theory]
    [InlineData(PreemptionMode.Recompute, 0)]
    [InlineData(PreemptionMode.Swap, 1000)]
    public void Under_pressure_the_gpus_hits_count_returns_and_first_starts_do_not(PreemptionMode mode, int swapBlocks)
    {
        // Many requests on three shared prefixes in a GPU too small for them: pre-emptions bring requests back. A
        // request returning by recompute or by swap-in finds its own blocks still cached, and the GPU counts them.
        var cache = Gpu(12);
        var (scheduler, steps) = Make(cache, budget: 16, chunked: true, preemption: mode, swapBlocks: swapBlocks);
        var requests = Enumerable.Range(0, 30)
            .Select(i => Req(i, i * 2, 12, 10, (ulong)(i % 3 + 1), (ulong)(i % 3 + 10), (ulong)(100 + i))).ToList();

        RunWithin(scheduler, requests);

        long found = requests.Sum(r => (long)r.FoundAtFirstStart!.Value);
        Assert.True(steps.Sum(s => s.Preempted) > 0, "no pre-emption: the test checks nothing");
        Assert.True(found > 0, "nothing shared was found");
        if (mode == PreemptionMode.Swap)
            // Room for every swap, so none fall back to recompute: the extra hits come from swap-ins.
            Assert.Equal(steps.Sum(s => s.Preempted), requests.Sum(r => r.SwapOuts));
        Assert.True(found < cache.Stats.HitBlocks * Bs, $"found {found}, hits {cache.Stats.HitBlocks}: returns should add hits");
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

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Blocks_evicted_to_the_cpu_tier_cost_copy_time_only_when_asked(bool charge)
    {
        // The requests of the test above. The third evicts 2 blocks down. The last loads 2 up and, needing 3 blocks of
        // a full GPU, evicts 3 down.
        var cache = new TieredCache(3, Bs, new LruPolicy(), cpuCapacity: 8);
        var (scheduler, steps) = Make(cache, budget: 8, chargeMovesDown: charge);
        var again = Req(3, 3_000, 9, 1, 1, 2);

        scheduler.Run([Req(0, 0, 8, 1, 1, 2), Req(1, 1_000, 4, 1, 5), Req(2, 2_000, 8, 1, 6, 7), again]);

        Assert.Equal((2L, 5L), (cache.Tiers.LoadedFromCpu, cache.Tiers.MovedToCpu));
        Assert.Equal(charge ? [0, 0, 2, 5] : [0, 0, 0, 2], steps.Select(s => s.BlocksCopied));
        Assert.Equal(3_000 + Ms(1, 8, copies: charge ? 5 : 2), again.FirstTokenMs!.Value, 9);
    }

    [Fact]
    public void A_growing_requests_evictions_are_charged_in_the_step_that_makes_them()
    {
        // A GPU of 2 with key 1 kept. The second request's prompt takes the empty block, and its 5th token needs
        // another, so key 1 moves down in its second step.
        var cache = new TieredCache(2, Bs, new LruPolicy(), cpuCapacity: 8);
        var (scheduler, steps) = Make(cache, chargeMovesDown: true);

        scheduler.Run([Req(0, 0, 4, 1, 1), Req(1, 1_000, 4, 3, 2)]);

        Assert.Equal([0, 0, 1, 0], steps.Select(s => s.BlocksCopied));
        Assert.Equal(Ms(1, 4, copies: 1), steps[2].EndMs - steps[2].StartMs, 9);
    }

    [Fact]
    public void With_chunked_prefill_a_long_prompt_is_read_over_several_steps_holding_blocks_only_for_what_is_computed()
    {
        var cache = Gpu(8);
        var held = new List<int>();
        var steps = new List<StepRecord>();
        var scheduler = new Scheduler(cache, Cost, new SchedulerOptions(4, 16, chunkedPrefill: true, PreemptionMode.None))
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
        Assert.All(steps, s => Assert.Equal(0, s.Preempted));
        // Observed for seeds 4 and 5, 14 and 13 waits and 117 and 115 evictions, and with chunking (budget 6) 7 and
        // 10 waits and 114 and 112 evictions.
        int waits = steps.Sum(s => s.WaitedForBlocks);
        Assert.True(waits > 5, $"only {waits} waits");
        Assert.True(cache.Stats.Evictions > 50, $"only {cache.Stats.Evictions} evictions");
    }

    /// <summary>
    /// GPU of 4. a (prompt 4, key 1) and b (prompt 4, key 2) both write 9 tokens and grow side by side. When a needs
    /// its third block nothing is free, so b, the latest, is pre-empted: its two full blocks (key 2 and its first
    /// output block) are kept, and a's grow evicts the deeper one. Nothing is admitted in that step. b can't come back
    /// until a finishes; then it finds key 2 only and computes its other 5 tokens (prompt 4 plus 5 written, less 4).
    /// </summary>
    [Fact]
    public void With_recompute_the_latest_request_is_preempted_and_comes_back_after()
    {
        var cache = Gpu(4);
        var (scheduler, steps) = Make(cache, preemption: PreemptionMode.Recompute);
        var a = Req(0, 0, input: 4, output: 9, 1);
        var b = Req(1, 0, input: 4, output: 9, 2);

        RunWithin(scheduler, [a, b]);

        Assert.Equal([8, 2, 2, 2, 2, 1, 1, 1, 1, 5, 1, 1, 1], steps.Select(s => s.BatchedTokens));
        Assert.Equal([0L, 8, 10, 12, 14, 8, 9, 10, 11, 4, 9, 10, 11], steps.Select(s => s.ContextTokens));
        Assert.Equal([0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], steps.Select(s => s.Preempted));
        Assert.Equal((1, 1), (steps[5].Running, steps[5].Waiting));
        Assert.All(steps, s => Assert.Equal(0, s.WaitedForBlocks));
        Assert.Equal((0, 1), (a.Preemptions, b.Preemptions));
        Assert.Equal(steps[0].EndMs, b.FirstTokenMs);
        Assert.Equal(steps[8].EndMs, a.FinishMs);
        Assert.Equal(steps[12].EndMs, b.FinishMs);
        Assert.Equal((3L, 1L), (cache.Stats.Admitted, cache.Stats.HitBlocks));
        // That one hit is b finding its own block on return. Neither found anything when it first started.
        Assert.Equal((0, 0), (a.FoundAtFirstStart, b.FoundAtFirstStart));
        // b wrote 5 tokens, stalled from step 5 to step 8, then wrote 4 more. It had computed 8 tokens when
        // pre-empted; on return it reused 4 (key 2) and computed 5, of which 4 it had before.
        Assert.Equal([.. new[] { 0, 1, 2, 3, 4, 9, 10, 11, 12 }.Select(i => steps[i].EndMs)], b.TokenTimesMs);
        Assert.Equal((0, 4), (a.RecomputedTokens, b.RecomputedTokens));
    }

    /// <summary>
    /// GPU of 4. b's prompt (6 tokens) puts it a block ahead of a, so b is the one that can't grow, and as the latest
    /// it pre-empts itself. Its two full blocks stay cached: key 2 and its first output block, whose key it made.
    /// When a finishes, b finds both (8 tokens ready) and computes only the one token left of 9.
    /// </summary>
    [Fact]
    public void With_recompute_a_request_can_preempt_itself_and_finds_its_own_output_block_again()
    {
        var cache = Gpu(4);
        var (scheduler, steps) = Make(cache, preemption: PreemptionMode.Recompute);
        var a = Req(0, 0, input: 4, output: 5, 1);
        var b = Req(1, 0, input: 6, output: 6, 2);

        RunWithin(scheduler, [a, b]);

        Assert.Equal([10, 2, 2, 1, 1, 1, 1, 1], steps.Select(s => s.BatchedTokens));
        Assert.Equal([0L, 10, 12, 6, 7, 8, 9, 10], steps.Select(s => s.ContextTokens));
        Assert.Equal([0, 0, 0, 1, 0, 0, 0, 0], steps.Select(s => s.Preempted));
        Assert.Equal((1, 1), (steps[3].Running, steps[3].Waiting));
        Assert.Equal((0, 1), (a.Preemptions, b.Preemptions));
        Assert.Equal(steps[4].EndMs, a.FinishMs);
        Assert.Equal(steps[7].EndMs, b.FinishMs);
        Assert.Equal(2L, cache.Stats.HitBlocks);
        Assert.Equal((6, 6), (b.GeneratedTokens, b.OutputTokens));
        // b kept both full blocks (8 tokens), all it had computed, so nothing is computed twice.
        Assert.Equal(0, b.RecomputedTokens);
    }

    /// <summary>
    /// The recompute trace above with swap. When a needs its third block, b is swapped out: its two blocks are
    /// copied to the CPU (step 5 copies 2) and released, keeping its full blocks cached, and a's grow evicts the
    /// deeper one. b can't come back until a finishes. Then key 2 is still on the GPU, its first output block is
    /// copied back (step 9 copies 1), and it computes only its next token, not 5 tokens as with recompute.
    /// </summary>
    [Fact]
    public void With_swap_the_latest_request_is_copied_out_and_back_and_computes_only_its_next_token()
    {
        var cache = Gpu(4);
        var (scheduler, steps) = Make(cache, preemption: PreemptionMode.Swap, swapBlocks: 8);
        var a = Req(0, 0, input: 4, output: 9, 1);
        var b = Req(1, 0, input: 4, output: 9, 2);

        RunWithin(scheduler, [a, b]);

        Assert.Equal([8, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1], steps.Select(s => s.BatchedTokens));
        Assert.Equal([0L, 8, 10, 12, 14, 8, 9, 10, 11, 8, 9, 10, 11], steps.Select(s => s.ContextTokens));
        Assert.Equal([0, 0, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0], steps.Select(s => s.BlocksCopied));
        Assert.Equal([0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], steps.Select(s => s.Preempted));
        Assert.Equal([0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], steps.Select(s => s.SwappedOut));
        Assert.Equal([0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0], steps.Select(s => s.SwappedIn));
        Assert.Equal((1, 1), (b.Preemptions, b.SwapOuts));
        Assert.Equal(steps[0].EndMs, b.FirstTokenMs);
        Assert.Equal(steps[12].EndMs, b.FinishMs);
        Assert.Equal(1L, cache.Stats.HitBlocks);
        Assert.Equal(Ms(1, 8, copies: 2), steps[5].EndMs - steps[5].StartMs, 9);
        // b's tokens stop while it is swapped out, steps 5 to 8, and nothing is computed twice.
        Assert.Equal([.. new[] { 0, 1, 2, 3, 4, 9, 10, 11, 12 }.Select(i => steps[i].EndMs)], b.TokenTimesMs);
        Assert.Equal(0, b.RecomputedTokens);
    }

    /// <summary>
    /// GPU of 3, budget 5, chunked. a (prompt 4, key 1), b (prompt 9, keys 1 2) and c (prompt 8, keys 1 2) all write 4
    /// tokens. b starts with 1 token of block 2 and is swapped out in step 1 with 5 tokens computed; its half-done
    /// block 2 is forgotten. c, with the same prompt, then fills block 2, and is itself swapped out in step 3 with both
    /// blocks full. When b resumes in step 4 the GPU holds 8 of its tokens, more than the 5 it had: it copies nothing
    /// back and computes 1 token instead of 4.
    /// </summary>
    [Fact]
    public void With_swap_a_resuming_request_reuses_what_another_request_computed_meanwhile()
    {
        var (scheduler, steps) = Make(Gpu(3), budget: 5, chunked: true, preemption: PreemptionMode.Swap, swapBlocks: 20);
        var a = Req(0, 0, input: 4, output: 4, 1);
        var b = Req(1, 0, input: 9, output: 4, 1, 2);
        var c = Req(2, 0, input: 8, output: 4, 1, 2);

        RunWithin(scheduler, [a, b, c]);

        Assert.Equal([5, 1, 5, 1, 1, 1, 1, 1, 1, 1, 1], steps.Select(s => s.BatchedTokens));
        Assert.Equal([4L, 4, 9, 6, 8, 9, 10, 11, 8, 9, 10], steps.Select(s => s.ContextTokens));
        Assert.Equal([0, 2, 0, 2, 0, 0, 0, 0, 0, 0, 0], steps.Select(s => s.BlocksCopied));
        Assert.Equal([0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0], steps.Select(s => s.SwappedOut));
        Assert.Equal([0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0], steps.Select(s => s.SwappedIn));
        Assert.Equal((0, 1, 1), (a.SwapOuts, b.SwapOuts, c.SwapOuts));
        Assert.Equal(steps[7].EndMs, b.FinishMs);
        Assert.Equal(steps[10].EndMs, c.FinishMs);
    }

    /// <summary>
    /// Four requests on one prompt chain, found by a search over small cases (not worked by hand): one of them returns
    /// from swap to find a whole block more of its prompt on the GPU than it had computed, a block another request
    /// completes in that same step (vLLM caches a block once the tokens scheduled in the step fill it). Nothing may
    /// be copied back for it, no step may copy a negative number of blocks, and every step must match the reference.
    /// </summary>
    [Fact]
    public void With_swap_a_request_can_return_a_whole_block_ahead_and_copies_nothing_back()
    {
        var (scheduler, steps) = Make(Gpu(4), budget: 8, chunked: true, preemption: PreemptionMode.Swap, swapBlocks: 30);
        List<SimRequest> requests = [Req(0, 1, 5, 3, 1), Req(1, 1, 15, 1, 1, 2, 3), Req(2, 1, 12, 3, 1, 2, 3), Req(3, 1, 4, 5, 1)];
        var reference = new ReferenceScheduler(4, Bs, Cost, 8, 16, chunked: true, PreemptionMode.Swap, 30);
        var jobs = reference.Run([.. requests.Select(r => new ReferenceScheduler.Job
        {
            Id = r.Id, Arrival = r.ArrivalMs, Keys = [.. r.BlockKeys(r.MostFullBlocks)], Prompt = r.PromptTokens, Output = r.OutputTokens,
        })]);

        RunWithin(scheduler, requests);

        Assert.Equal(1, reference.SwapInsAhead);
        Assert.All(steps, s => Assert.True(s.BlocksCopied >= 0));
        Assert.True(steps.Sum(s => s.SwappedIn) > 0);
        Assert.Equal(steps.Sum(s => s.SwappedOut), steps.Sum(s => s.SwappedIn));
        Assert.Equal(reference.Steps.Select(e => (e.Batched, e.Copies, e.SwappedOut, e.SwappedIn)),
            steps.Select(g => (g.BatchedTokens, g.BlocksCopied, g.SwappedOut, g.SwappedIn)));
        Assert.Equal(jobs.Select(j => j.Finish), requests.Select(r => r.FinishMs));
    }

    [Fact]
    public void With_swap_space_too_small_the_request_is_recomputed_instead()
    {
        var (scheduler, steps) = Make(Gpu(4), preemption: PreemptionMode.Swap, swapBlocks: 1);
        var a = Req(0, 0, input: 4, output: 9, 1);
        var b = Req(1, 0, input: 4, output: 9, 2);

        RunWithin(scheduler, [a, b]);

        // b holds 2 blocks and only 1 fits, so it goes the recompute way: the same steps as with recompute.
        Assert.Equal([8, 2, 2, 2, 2, 1, 1, 1, 1, 5, 1, 1, 1], steps.Select(s => s.BatchedTokens));
        Assert.All(steps, s => Assert.Equal((0, 0, 0), (s.BlocksCopied, s.SwappedOut, s.SwappedIn)));
        Assert.Equal((1, 0), (b.Preemptions, b.SwapOuts));
    }

    [Fact]
    public void Without_preemption_the_same_requests_wait_for_blocks_instead()
    {
        var (scheduler, steps) = Make(Gpu(4));
        var a = Req(0, 0, input: 4, output: 5, 1);
        var b = Req(1, 0, input: 6, output: 6, 2);

        RunWithin(scheduler, [a, b]);

        Assert.Equal((0, 0), (a.Preemptions, b.Preemptions));
        Assert.All(steps, s => Assert.Equal(0, s.Preempted));
        Assert.True(steps.Sum(s => s.WaitedForBlocks) > 0);
    }

    /// <summary>
    /// With recompute, the random runs pre-empt instead of waiting. Same checks, and every request still finishes.
    /// </summary>
    [Theory]
    [InlineData(4, false)]
    [InlineData(5, false)]
    [InlineData(4, true)]
    [InlineData(5, true)]
    public void On_a_small_gpu_with_recompute_requests_are_preempted_and_still_all_finish(int seed, bool chunked)
    {
        var (cache, steps) = CheckRun(seed, capacity: 7, budget: chunked ? 6 : 20, maxRunning: 3, chunked, maxPrompt: 8,
            maxOutput: 5, maxGapMs: 2, minHits: 5, PreemptionMode.Recompute);
        int preempted = steps.Sum(s => s.Preempted);
        Assert.True(preempted > 5, $"only {preempted} pre-emptions");
        Assert.All(steps, s => Assert.Equal(0, s.WaitedForBlocks));
    }

    /// <summary>
    /// Recompute on a small GPU with a CPU tier: a returning request can load its blocks back, and an early release
    /// must keep every block that was loaded. Every request finishes and the counts add up, copies included.
    /// </summary>
    [Theory]
    [InlineData(4, false, false)]
    [InlineData(5, true, false)]
    [InlineData(4, false, true)]
    [InlineData(5, true, true)]
    public void With_recompute_on_tiers_requests_are_preempted_load_blocks_back_and_all_finish(int seed, bool chunked, bool charge)
    {
        var rng = new Random(seed);
        var cache = new TieredCache(7, Bs, new LruPolicy(), cpuCapacity: 40);
        var (scheduler, steps) = Make(cache, budget: chunked ? 6 : 20, maxRunning: 3, chunked, PreemptionMode.Recompute, chargeMovesDown: charge);
        long t = 0;
        var requests = Enumerable.Range(0, 300).Select(i =>
        {
            t += rng.Next(0, 2);
            int full = rng.Next(0, 3);
            int input = Math.Max(1, full * Bs + rng.Next(0, Bs));
            var keys = Enumerable.Range(0, full).Select(k => (ulong)(1 + rng.Next(3) * 10 + k)).ToArray();
            return Req(i, t, input, 1 + rng.Next(5), keys);
        }).ToList();

        RunWithin(scheduler, requests);

        Assert.All(requests, r => Assert.Equal((RequestState.Finished, r.OutputTokens), (r.State, r.GeneratedTokens)));
        // Nothing is held at the end: every block is empty or kept.
        Assert.Equal(cache.Capacity, cache.AvailableBlocks);
        int preempted = steps.Sum(s => s.Preempted);
        long loaded = cache.Tiers.LoadedFromCpu + cache.Tiers.LoadedFromDisk;
        Assert.Equal(requests.Sum(r => r.Preemptions), preempted);
        Assert.Equal(300 + preempted, cache.Stats.Admitted);
        Assert.Equal(loaded + (charge ? cache.Tiers.MovedToCpu : 0), steps.Sum(s => (long)s.BlocksCopied));
        // Observed 7 and 14 pre-emptions, 110 and 120 blocks loaded, without the charge.
        Assert.True(preempted > 3 && loaded > 50, $"{preempted} pre-emptions, {loaded} loads");
    }

    /// <summary>
    /// Swap on a GPU of 5, with swap space for 2 blocks, so some pre-emptions swap and some fall back to
    /// recompute. Every request swapped out comes back, and every request finishes.
    /// </summary>
    [Theory]
    [InlineData(4, false)]
    [InlineData(5, false)]
    [InlineData(4, true)]
    [InlineData(5, true)]
    public void On_a_small_gpu_with_swap_requests_swap_or_fall_back_and_still_all_finish(int seed, bool chunked)
    {
        var (cache, steps) = CheckRun(seed, capacity: 5, budget: chunked ? 6 : 20, maxRunning: 3, chunked, maxPrompt: 8,
            maxOutput: 5, maxGapMs: 2, minHits: 5, PreemptionMode.Swap, swapBlocks: 2);
        int preempted = steps.Sum(s => s.Preempted), swappedOut = steps.Sum(s => s.SwappedOut);
        Assert.Equal(swappedOut, steps.Sum(s => s.SwappedIn));
        // Observed 32 to 61 swapped out and 5 to 7 recomputed for want of swap space.
        Assert.True(swappedOut > 20 && preempted - swappedOut > 2, $"{swappedOut} swapped, {preempted - swappedOut} recomputed");
        Assert.All(steps, s => Assert.Equal(0, s.WaitedForBlocks));
    }

    // A run with cancellations given to Run.
    private static void RunWithin(Scheduler scheduler, List<SimRequest> requests, params Cancellation[] cancels) =>
        Assert.True(Task.Run(() => scheduler.Run(requests, cancels)).Wait(TimeSpan.FromSeconds(20)), "the run hung");

    /// <summary>
    /// b waits behind a (at most 1 running) and is cancelled the moment both arrive, so only a runs. A cancel is
    /// applied after the arrivals due at the same time.
    /// </summary>
    [Fact]
    public void A_waiting_request_cancelled_never_runs()
    {
        var (scheduler, steps) = Make(Gpu(8), maxRunning: 1);
        var a = Req(0, 0, input: 4, output: 3, 1);
        var b = Req(1, 0, input: 4, output: 3, 2);

        RunWithin(scheduler, [a, b], new Cancellation(1, 0));

        Assert.Equal([4, 1, 1], steps.Select(s => s.BatchedTokens));
        Assert.Equal((RequestState.Finished, RequestState.Cancelled), (a.State, b.State));
        Assert.Equal(0, b.CancelledMs);
        Assert.Equal((0, 0), (b.ComputedTokens, b.GeneratedTokens));
        Assert.Null(b.FirstTokenMs);
    }

    /// <summary>
    /// a and b (prompt 4, output 6) run together; a is cancelled after step 1, with 5 tokens computed. Its full prompt
    /// block stays cached, as vLLM frees an aborted request's blocks into the prefix cache, and c (prompt 5, key 1)
    /// arriving at 1000 ms reuses it: it computes 1 token from a context of 4.
    /// </summary>
    [Fact]
    public void A_running_request_cancelled_leaves_its_full_blocks_cached()
    {
        var cache = Gpu(8);
        var (scheduler, steps) = Make(cache);
        var a = Req(0, 0, input: 4, output: 6, 1);
        var b = Req(1, 0, input: 4, output: 6, 2);
        var c = Req(2, 1000, input: 5, output: 1, 1);
        double afterStep1 = Ms(8, 0) + Ms(2, 8);

        RunWithin(scheduler, [a, b, c], new Cancellation(0, afterStep1));

        Assert.Equal([8, 2, 1, 1, 1, 1, 1], steps.Select(s => s.BatchedTokens));
        Assert.Equal([0L, 8, 5, 6, 7, 8, 4], steps.Select(s => s.ContextTokens));
        Assert.Equal(steps[1].EndMs, a.CancelledMs);
        Assert.Equal((RequestState.Cancelled, 5, 2), (a.State, a.ComputedTokens, a.GeneratedTokens));
        Assert.Equal(steps[5].EndMs, b.FinishMs);
        Assert.Equal(1000, steps[6].StartMs);
        Assert.Equal(1, cache.Stats.HitBlocks);
        Assert.Equal(0, cache.Blocks.Held);
    }

    /// <summary>
    /// Chunked, budget 6: a (prompt 12, keys 1 2 3) computes 6 tokens in step 0, so block 2 is half done when a is
    /// cancelled. Only block 1 stays cached; vLLM never caches a block that isn't full. c (prompt 13, same keys)
    /// arriving at 1000 ms reuses block 1 alone and computes the other 9 tokens in two steps, 6 then 3.
    /// </summary>
    [Fact]
    public void A_request_cancelled_partway_through_its_prompt_keeps_only_its_full_blocks()
    {
        var cache = Gpu(8);
        var (scheduler, steps) = Make(cache, budget: 6, chunked: true);
        var a = Req(0, 0, input: 12, output: 1, 1, 2, 3);
        var c = Req(2, 1000, input: 13, output: 1, 1, 2, 3);

        RunWithin(scheduler, [a, c], new Cancellation(0, Ms(6, 0)));

        Assert.Equal([6, 6, 3], steps.Select(s => s.BatchedTokens));
        Assert.Equal([0L, 4, 10], steps.Select(s => s.ContextTokens));
        Assert.Equal((RequestState.Cancelled, 6, 0), (a.State, a.ComputedTokens, a.GeneratedTokens));
        Assert.Equal(steps[2].EndMs, c.FinishMs);
        Assert.Equal(1, cache.Stats.HitBlocks);
    }

    /// <summary>
    /// The swap trace (GPU 4, swap 8, a and b prompt 4 output 9) with b cancelled while swapped out, after step 5.
    /// Its swap space is freed, nothing is copied back, and a runs on as before and finishes at step 8.
    /// </summary>
    [Fact]
    public void A_swapped_request_cancelled_frees_its_swap_space()
    {
        var cache = Gpu(4);
        var (scheduler, steps) = Make(cache, preemption: PreemptionMode.Swap, swapBlocks: 8);
        var a = Req(0, 0, input: 4, output: 9, 1);
        var b = Req(1, 0, input: 4, output: 9, 2);
        double afterStep5 = Ms(8, 0) + Ms(2, 8) + Ms(2, 10) + Ms(2, 12) + Ms(2, 14) + Ms(1, 8, copies: 2);

        RunWithin(scheduler, [a, b], new Cancellation(1, afterStep5));

        Assert.Equal([8, 2, 2, 2, 2, 1, 1, 1, 1], steps.Select(s => s.BatchedTokens));
        Assert.Equal([0, 0, 0, 0, 0, 2, 0, 0, 0], steps.Select(s => s.BlocksCopied));
        Assert.Equal([0, 0, 0, 0, 0, 1, 0, 0, 0], steps.Select(s => s.SwappedOut));
        Assert.All(steps, s => Assert.Equal(0, s.SwappedIn));
        Assert.Equal(steps[5].EndMs, b.CancelledMs);
        Assert.Equal((RequestState.Cancelled, 1, 1), (b.State, b.SwapOuts, b.Preemptions));
        Assert.Equal(steps[8].EndMs, a.FinishMs);
        Assert.Equal(0, scheduler.SwapBlocksUsed);
        Assert.Equal(0, cache.Blocks.Held);
    }

    [Fact]
    public void A_cancel_for_a_finished_request_is_skipped_and_a_second_cancel_too()
    {
        var (scheduler, _) = Make(Gpu(8), maxRunning: 1);
        var a = Req(0, 0, input: 4, output: 1, 1);
        var b = Req(1, 0, input: 4, output: 3, 2);

        // a finishes in step 0; b is cancelled at 0.5 ms (applied at the end of step 0), then again later.
        RunWithin(scheduler, [a, b], new Cancellation(0, 0.5), new Cancellation(1, 0.5), new Cancellation(1, 0.6));

        Assert.True(a.FinishMs > 0.6);
        Assert.Equal(RequestState.Finished, a.State);
        Assert.Null(a.CancelledMs);
        Assert.Equal(RequestState.Cancelled, b.State);
        Assert.Equal(a.FinishMs, b.CancelledMs);
    }

    /// <summary>
    /// Without pre-emption, a request needing 3 blocks on a GPU of 2 heads the queue and nothing can run. Its cancel
    /// at 7 ms is the only thing left to happen, so the clock moves to it, and the small request behind runs.
    /// </summary>
    [Fact]
    public void A_stuck_run_waits_for_a_pending_cancel()
    {
        var (scheduler, steps) = Make(Gpu(2));
        var big = Req(0, 0, input: 12, output: 1, 1, 2, 3);
        var small = Req(1, 0, input: 4, output: 2, 4);

        RunWithin(scheduler, [big, small], new Cancellation(0, 7));

        Assert.Equal(7, big.CancelledMs);
        Assert.Equal(7, steps[0].StartMs);
        Assert.Equal(RequestState.Finished, small.State);
        Assert.Throws<InvalidOperationException>(() => Make(Gpu(2)).Scheduler.Run(
            [Req(0, 0, input: 12, output: 1, 1, 2, 3), Req(1, 0, input: 4, output: 2, 4)]));
    }

    [Fact]
    public void Bad_cancellations_are_refused_before_the_run()
    {
        List<SimRequest> Two() => [Req(0, 0, input: 4, output: 2, 1), Req(1, 5, input: 4, output: 2, 2)];
        var (scheduler, steps) = Make(Gpu(8));
        Assert.Throws<ArgumentException>(() => scheduler.Run(Two(), [new Cancellation(9, 10)]));
        Assert.Throws<ArgumentException>(() => scheduler.Run(Two(), [new Cancellation(1, 4.9)]));
        Assert.Throws<ArgumentException>(() => scheduler.Run(Two(), [new Cancellation(1, double.NaN)]));
        Assert.Throws<ArgumentException>(() => scheduler.Run(Two(), [new Cancellation(1, double.PositiveInfinity)]));
        Assert.Throws<ArgumentNullException>(() => scheduler.Run(Two(), null!));
        Assert.Empty(steps);
    }

    /// <summary>
    /// 300 random requests on a small GPU, a third of them cancelled at a random time after they arrive, in every
    /// mode and on the tiered cache. Every other request finishes, every cancelled one stops for good, and at the end
    /// nothing is held on the GPU or in swap space.
    /// </summary>
    [Theory]
    [InlineData(1, PreemptionMode.None, false, false)]
    [InlineData(2, PreemptionMode.None, true, false)]
    [InlineData(3, PreemptionMode.Recompute, false, false)]
    [InlineData(4, PreemptionMode.Recompute, true, false)]
    [InlineData(5, PreemptionMode.Swap, false, false)]
    [InlineData(6, PreemptionMode.Swap, true, false)]
    [InlineData(7, PreemptionMode.Recompute, true, true)]
    [InlineData(8, PreemptionMode.None, false, true)]
    public void With_random_cancellations_every_other_request_finishes_and_nothing_is_left_held(
        int seed, PreemptionMode mode, bool chunked, bool tiered)
    {
        var rng = new Random(seed);
        // Without pre-emption a GPU must fit 3 of the largest requests (5 blocks each), or running ones can all wait.
        int gpu = mode == PreemptionMode.None ? 15 : 6;
        // Arrivals spaced so the queue stays short and cancellations reach running requests, not only waiting ones.
        int gap = mode == PreemptionMode.None ? 25 : 60;
        IGrowableBlockManager cache = tiered ? new TieredCache(gpu, Bs, new LruPolicy(), cpuCapacity: 20) : Gpu(gpu);
        var steps = new List<StepRecord>();
        var scheduler = new Scheduler(cache, Cost,
            new SchedulerOptions(chunked ? 6 : 20, 3, chunked, mode, mode == PreemptionMode.Swap ? 3 : 0)) { OnStep = steps.Add };
        long t = 0;
        var requests = Enumerable.Range(0, 300).Select(i =>
        {
            t += rng.Next(0, gap);
            int input = 1 + rng.Next(12);
            var keys = Enumerable.Range(0, input / Bs).Select(k => (ulong)(1 + rng.Next(3) * 10 + k)).ToArray();
            return Req(i, t, input, 1 + rng.Next(6), keys);
        }).ToList();
        var cancels = requests.Where(_ => rng.Next(3) == 0).Select(r => new Cancellation(r.Id, r.ArrivalMs + rng.Next(0, 3 * gap))).ToArray();

        RunWithin(scheduler, requests, cancels);

        var cancelled = requests.Where(r => r.State == RequestState.Cancelled).ToList();
        Assert.All(requests.Where(r => r.State != RequestState.Cancelled), r =>
        {
            Assert.Equal(RequestState.Finished, r.State);
            Assert.Equal(r.OutputTokens, r.GeneratedTokens);
        });
        var asked = cancels.ToDictionary(c => c.RequestId, c => c.AtMs);
        Assert.All(cancelled, r =>
        {
            Assert.True(r.CancelledMs >= asked[r.Id], $"request {r.Id} cancelled at {r.CancelledMs}, asked {asked[r.Id]}");
            Assert.Null(r.FinishMs);
        });
        // A cancel is applied at the first step start at or after its time: no step starts between the two.
        Assert.All(cancelled, r => Assert.DoesNotContain(steps, s => s.StartMs >= asked[r.Id] && s.StartMs < r.CancelledMs));
        Assert.Equal(cache.Capacity, cache.AvailableBlocks);
        Assert.Equal(0, scheduler.SwapBlocksUsed);
        Assert.Equal(requests.Sum(r => r.Preemptions), steps.Sum(s => s.Preempted));
        int waiting = cancelled.Count(r => r.GeneratedTokens == 0 && r.ComputedTokens == 0);
        int partway = cancelled.Count(r => r.GeneratedTokens > 0);
        int preempted = steps.Sum(s => s.Preempted), swapped = steps.Sum(s => s.SwappedOut);
        // Observed per row: 18 to 85 cancelled (the rest had finished first), 3 to 66 before any token, 14 to 35
        // partway, 12 to 36 pre-emptions with pre-emption on, 19 and 32 swaps with swap.
        Assert.True(cancelled.Count > 15 && waiting > 2 && partway > 10, $"{cancelled.Count} cancelled: {waiting} before any token, {partway} partway");
        Assert.True(mode == PreemptionMode.None || preempted > 10, $"only {preempted} pre-empted");
        Assert.True(mode != PreemptionMode.Swap || swapped > 10, $"only {swapped} swapped");
    }

    /// <summary>300 random requests with shared prefixes; every step and every request is checked.</summary>
    private static (PrefixCache Cache, List<StepRecord> Steps) CheckRun(
        int seed, int capacity, int budget, int maxRunning, bool chunked, int maxPrompt, int maxOutput, int maxGapMs, int minHits,
        PreemptionMode preemption = PreemptionMode.None, int swapBlocks = 0)
    {
        var rng = new Random(seed);
        var cache = Gpu(capacity);
        var steps = new List<StepRecord>();
        var held = new List<int>();
        var scheduler = new Scheduler(cache, Cost, new SchedulerOptions(budget, maxRunning, chunked, preemption, swapBlocks))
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
            // One time per token, each at the end of a step, first and last matching the first token and the finish.
            Assert.Equal(r.OutputTokens, r.TokenTimesMs.Count);
            Assert.Equal((r.FirstTokenMs, r.FinishMs), (r.TokenTimesMs[0], r.TokenTimesMs[^1]));
            Assert.All(r.TokenTimesMs, t => Assert.Contains(steps, s => s.EndMs == t));
            Assert.True(r.TokenTimesMs.Zip(r.TokenTimesMs.Skip(1)).All(p => p.Second > p.First));
        });
        // Only a recompute pre-emption loses computed tokens; a swap keeps them. With none, nothing is computed twice.
        int recomputePreemptions = steps.Sum(s => s.Preempted - s.SwappedOut);
        if (recomputePreemptions == 0)
            Assert.Equal(0, requests.Sum(r => r.RecomputedTokens));
        // Observed with swap 13 to 17 tokens recomputed after 5 to 7 fallbacks. With recompute 0, 1, 2 and 9 after 6 to 9
        // pre-emptions: most are a request pre-empting itself when it needs a new block, which is when its computed
        // tokens fill whole blocks, so it keeps them all. Tokens are lost when another request is the victim (its
        // half-done block), when a chunk pre-empts itself partway through a block, or when kept blocks are evicted
        // before the request returns. The hand traces pin exact counts.
        else if (preemption == PreemptionMode.Swap)
            Assert.True(requests.Sum(r => r.RecomputedTokens) > 5, $"only {requests.Sum(r => r.RecomputedTokens)} recomputed");
        Assert.All(held, h => Assert.InRange(h, 0, cache.Capacity));
        Assert.Equal(0, cache.Blocks.Held);
        // Every request starts once, plus once more after each pre-emption (a swapped request starts again too).
        Assert.Equal(300 + requests.Sum(r => r.Preemptions), cache.Stats.Admitted);
        Assert.Equal(requests.Sum(r => r.SwapOuts), steps.Sum(s => s.SwappedOut));
        Assert.Equal(requests.Sum(r => r.Preemptions), steps.Sum(s => s.Preempted));
        Assert.True(cache.Stats.HitBlocks > minHits, $"only {cache.Stats.HitBlocks} hit blocks");
        return (cache, steps);
    }

    [Fact]
    public void Bad_setup_throws()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new SchedulerOptions(0, 4, chunkedPrefill: true, PreemptionMode.None));
        Assert.Throws<ArgumentOutOfRangeException>(() => new SchedulerOptions(8, 0, chunkedPrefill: true, PreemptionMode.None));
        Assert.Throws<ArgumentOutOfRangeException>(() => new SchedulerOptions(8, 4, chunkedPrefill: true, (PreemptionMode)7));
        Assert.Throws<ArgumentNullException>(() => new Scheduler(null!, Cost, new SchedulerOptions(8, 4, chunkedPrefill: false, PreemptionMode.None)));
        Assert.Throws<ArgumentOutOfRangeException>(() => new SchedulerOptions(8, 4, false, PreemptionMode.Swap, swapBlocks: -1));
        // Swap space means nothing without swap.
        Assert.Throws<ArgumentException>(() => new SchedulerOptions(8, 4, false, PreemptionMode.Recompute, swapBlocks: 4));
        Assert.Equal(0, new SchedulerOptions(8, 4, false, PreemptionMode.Swap).SwapBlocks);
        // V0's swap had no tier below the GPU; with one, a block could be counted as both swapped and loaded.
        Assert.Throws<ArgumentException>(() => new Scheduler(new TieredCache(8, Bs, new LruPolicy(), 8), Cost,
            new SchedulerOptions(8, 4, false, PreemptionMode.Swap, swapBlocks: 4)));
        // The swap mode refuses what recompute refuses, since it can fall back to recompute.
        Assert.Throws<ArgumentException>(() => Make(Gpu(6), budget: 8, preemption: PreemptionMode.Swap, swapBlocks: 4).Scheduler.Run([Req(9, 0, 4, 21, 1)]));

        // With recompute, a request that couldn't fit even alone would be pre-empted forever. vLLM refuses to start
        // when the KV cache can't hold one request of the longest length; here such a request is refused. Prompt 16
        // and output 5 hold at most 20 tokens with KV, 5 blocks, one more than a GPU of 4.
        var tooBig = Req(0, 0, 16, 5, 1, 2, 3, 4);
        // Without the check this run would never end, so it gets a time limit.
        var run = Task.Run(() => Make(Gpu(4), preemption: PreemptionMode.Recompute).Scheduler.Run([tooBig]));
        var thrown = Assert.Throws<AggregateException>(() => run.Wait(TimeSpan.FromSeconds(20)));
        Assert.IsType<ArgumentException>(thrown.InnerException);
        // Without chunking a returning request computes all it holds in one step, so with recompute it must fit the
        // budget. The reviewer's case: GPU 6, budget 8, prompt 4 and output 21 (24 tokens) would stall for good.
        var longRun = Req(0, 0, 4, 21, 1);
        Assert.Throws<ArgumentException>(() => Make(Gpu(6), budget: 8, preemption: PreemptionMode.Recompute).Scheduler.Run([longRun]));
        // 8 tokens at most fit a budget of 8; with chunking, or without pre-emption, the budget doesn't limit it.
        var fitsBudget = Req(0, 0, 4, 5, 1);
        Make(Gpu(6), budget: 8, preemption: PreemptionMode.Recompute).Scheduler.Run([fitsBudget]);
        Make(Gpu(6), budget: 8, chunked: true, preemption: PreemptionMode.Recompute).Scheduler.Run([Req(1, 0, 4, 21, 1)]);
        Make(Gpu(6), budget: 8).Scheduler.Run([Req(2, 0, 4, 21, 1)]);
        Assert.Equal(RequestState.Finished, fitsBudget.State);

        // 4 blocks hold it exactly: prompt 12 and output 5 hold 16 tokens with KV.
        var fits = Req(0, 0, 12, 5, 1, 2, 3);
        Make(Gpu(4), preemption: PreemptionMode.Recompute).Scheduler.Run([fits]);
        Assert.Equal(RequestState.Finished, fits.State);

        var (scheduler, _) = Make(Gpu(8));
        Assert.Throws<ArgumentException>(() => scheduler.Run([Req(0, 10, 4, 1, 1), Req(1, 5, 4, 1, 2)]));
        var wrongSize = SimRequest.From(0, new TraceRequest(0, [1UL], 1, 8, 1), blockSize: 8);
        Assert.Throws<ArgumentException>(() => Make(Gpu(8)).Scheduler.Run([wrongSize]));
    }
}
