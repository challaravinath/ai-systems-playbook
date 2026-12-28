using KvCache.Blocks;
using KvCache.Scheduling;
using KvCache.Sweep;
using KvCache.Tiers;
using KvCache.Traces;

namespace KvCache.Tests.Sweep;

public class SchedulerSweepTests
{
    // 40 requests, one every 100 ms: a shared first block, two of their own, a 100-token tail, 20 tokens out. A
    // prompt of 1,636 tokens takes longer than 100 ms to read, so the recorded speed is too fast for one GPU.
    private static readonly IReadOnlyList<TraceRequest> Small = [.. Enumerable.Range(0, 40).Select(i =>
        new TraceRequest(i * 100L, [1UL, (ulong)(i * 10 + 2), (ulong)(i * 10 + 3)], 100 + 20, 3 * 512 + 100, 20))];

    private static readonly Dictionary<string, IReadOnlyList<TraceRequest>> Traces = new() { ["small"] = Small };

    [Fact]
    public void The_base_speed_is_the_reference_cases_found_by_the_rule_against_its_slowest_replay()
    {
        var found = SchedulerSweep.BaseFor(Small, "small", Speeds.Normal);

        var reference = SchedulerGrid.Reference("small", Speeds.Normal);
        IReadOnlyList<SimRequest> At(double s) => SchedulerReplay.Run(SchedulerGrid.Cache(reference), SchedulerGrid.Cost(Speeds.Normal),
            SchedulerGrid.Options(Pressure.Recompute), Small, s).Requests;
        var queueFree = BaseSpeed.QueueFree(At(SchedulerSweep.SlowestSpeed));
        double expected = BaseSpeed.Find(s => BaseSpeed.KeepsUp(At(s), queueFree), SchedulerSweep.SlowestSpeed, SchedulerSweep.FastestSpeed);
        Assert.Equal(expected, found.Speed);
        Assert.Equal(queueFree, found.QueueFree);
        Assert.Equal(40, found.QueueFree.Count);
        Assert.InRange(found.Speed, SchedulerSweep.SlowestSpeed, 1);
    }

    [Fact]
    public void A_row_holds_what_a_direct_replay_of_its_case_gives()
    {
        var c = new SchedulerCase("small", 2, Pressure.Recompute, "ARC", Speeds.ComputeHalf, 0.5);
        double baseSpeed = 0.05;
        // Queue-free waits made up so the ratio is easy to check: 100 ms for every request.
        var free = Enumerable.Range(0, 40).ToDictionary(i => (long)i, _ => 100.0);

        var row = SchedulerSweep.RunCase(c, Small, new BaseLoad(baseSpeed, free));

        var cache = SchedulerGrid.Cache(c);
        var run = SchedulerReplay.Run(cache, SchedulerGrid.Cost(c.Speeds), SchedulerGrid.Options(c.Pressure), Small, baseSpeed * 2);
        var m = run.Metrics;
        Assert.Equal((c, 476, 0.05, 0.1), (row.Case, row.GpuBlocks, row.BaseSpeed, row.Speed));
        Assert.Equal((40, 0, 0, 40), (row.Requests, row.SkippedForBlocks, row.SkippedForBudget, row.Completed));
        Assert.Equal((m.DurationMs, m.RequestsPerSecond, m.OutputTokensPerSecond), (row.DurationMs, row.RequestsPerSecond, row.OutputTokensPerSecond));
        Assert.Equal((m.TtftMs.Mean, m.TtftMs.Median, m.TtftMs.Percentiles[0].Value), (row.TtftMeanMs, row.TtftMedianMs, row.TtftP99Ms));
        Assert.Equal((m.TpotMs.Mean, m.TpotMs.Percentiles[0].Value, m.ItlMs.Percentiles[0].Value), (row.TpotMeanMs, row.TpotP99Ms, row.ItlP99Ms));
        Assert.Equal((m.E2eMs.Mean, m.E2eMs.Percentiles[0].Value), (row.E2eMeanMs, row.E2eP99Ms));
        Assert.Equal(BaseSpeed.TtftGrowth(run.Requests, free), row.TtftGrowth);
        Assert.True(row.TtftGrowth > 0);
        Assert.Equal((m.Preemptions, m.SwappedOut, m.SwappedIn, m.BlocksCopied, m.RecomputedTokens),
            (row.Preemptions, row.SwappedOut, row.SwappedIn, row.BlocksCopied, row.RecomputedTokens));
        Assert.Equal((cache.Stats.HitBlocks, cache.Stats.MissBlocks, cache.Stats.Evictions), (row.HitBlocks, row.MissBlocks, row.Evictions));
        Assert.Equal((0L, 0L), (row.LoadedFromCpu, row.DroppedFromCpu));
        Assert.True(row.HitBlocks > 0, "the shared first block should be found");
        Assert.Equal(run.Requests.Sum(r => (long)r.FoundAtFirstStart!.Value), row.FoundAtFirstStart);
        // Every request but the first finds the shared block when it starts.
        Assert.Equal(39L * 512, row.FoundAtFirstStart);
    }

    [Fact]
    public void A_swap_run_gets_its_own_swap_space()
    {
        // Seven 67-block prompts fill 469 of the GPU's 476 blocks, then each writes 1,100 tokens, so some must be
        // pre-empted. With 4 GiB (64 blocks) the victim holds its whole prompt, 67 blocks or more, and doesn't fit;
        // 16 GiB (256 blocks) has room.
        IReadOnlyList<TraceRequest> trace = [.. Enumerable.Range(0, 12).Select(i =>
            new TraceRequest(0, [.. Enumerable.Range(0, 67).Select(k => (ulong)((i + 1) * 1_000 + k))], 1_100, 67 * 512, 1_100))];
        var c = new SchedulerCase("t", 1, Pressure.Swap, "LRU", Speeds.Normal, 0.5);
        var load = new BaseLoad(1, Enumerable.Range(0, 12).ToDictionary(i => (long)i, _ => 100.0));

        var small = SchedulerSweep.RunCase(c, trace, load);
        var large = SchedulerSweep.RunCase(c with { SwapGiB = 16 }, trace, load);

        Assert.True(small.Preemptions > 0, "nothing was pre-empted");
        Assert.Equal(0, small.SwappedOut);
        Assert.True(large.SwappedOut > 0, "nothing was swapped");
    }

    [Fact]
    public void A_cpu_tier_row_under_pressure_carries_the_tiers_traffic()
    {
        // Two 200-block prefixes, A and B, taken in turns, each request with 100 blocks of its own. Both prefixes and
        // one request's own blocks don't fit in the 476-block GPU, so the end of each prefix is pushed down to CPU
        // memory and loaded back next time. The blocks of their own are never used again, and over 24 requests they
        // overfill the 1,904-block CPU tier.
        IReadOnlyList<TraceRequest> heavy = [.. Enumerable.Range(0, 24).Select(i =>
            new TraceRequest(i * 1000L,
                [.. Enumerable.Range(0, 200).Select(k => (ulong)((i % 2 + 1) * 1_000_000 + k)),
                 .. Enumerable.Range(0, 100).Select(k => (ulong)((i + 10) * 1_000_000 + k))],
                10 + 4, 300 * 512 + 10, 4))];
        var c = new SchedulerCase("heavy", 4, Pressure.CpuTier, "LRU", Speeds.Normal, 0.5);

        var free = Enumerable.Range(0, 24).ToDictionary(i => (long)i, _ => 1.0);
        var row = SchedulerSweep.RunCase(c, heavy, new BaseLoad(0.25, free));

        var cache = (TieredCache)SchedulerGrid.Cache(c);
        SchedulerReplay.Run(cache, SchedulerGrid.Cost(c.Speeds), SchedulerGrid.Options(c.Pressure), heavy, 1);
        Assert.True(row.LoadedFromCpu > 0 && row.MovedToCpu > 0 && row.DroppedFromCpu > 0,
            $"loaded {row.LoadedFromCpu}, moved {row.MovedToCpu}, dropped {row.DroppedFromCpu}");
        Assert.Equal((cache.Tiers.LoadedFromCpu, cache.Tiers.MovedToCpu, cache.Tiers.DroppedFromCpu, cache.Tiers.CopiesDropped),
            (row.LoadedFromCpu, row.MovedToCpu, row.DroppedFromCpu, row.CopiesDropped));
        Assert.Equal((cache.Stats.HitBlocks, cache.Stats.PeakHeld), (row.HitBlocks, row.PeakHeld));
        Assert.Equal(24, row.Completed);
        Assert.Empty(SchedulerChecks.Problems(row));
    }

    [Fact]
    public void A_sweep_finds_each_base_speed_once_and_reports_rows_in_case_order()
    {
        IReadOnlyList<SchedulerCase> cases =
        [
            new("small", 1, Pressure.Recompute, "LRU", Speeds.Normal, 1),
            new("small", 4, Pressure.Swap, "LRU", Speeds.Normal, 0.5),
            new("small", 2, Pressure.Recompute, "LRU", Speeds.ComputeHalf, 1),
        ];
        var seen = new List<SchedulerRow>();

        var rows = SchedulerSweep.Run(Traces, cases, seen.Add);

        Assert.Equal(cases, rows.Select(r => r.Case));
        Assert.Equal(rows, seen);
        double normal = SchedulerSweep.BaseFor(Small, "small", Speeds.Normal).Speed;
        Assert.Equal((normal, normal), (rows[0].BaseSpeed, rows[1].BaseSpeed));
        Assert.Equal(normal * 4, rows[1].Speed, 12);
        var slowCompute = SchedulerSweep.BaseFor(Small, "small", Speeds.ComputeHalf);
        Assert.NotEqual(normal, slowCompute.Speed);
        Assert.Equal(slowCompute.Speed, rows[2].BaseSpeed);
        // Each case's growth is against its own speeds' queue-free waits, which differ with the compute speed.
        var normalFree = SchedulerSweep.BaseFor(Small, "small", Speeds.Normal).QueueFree;
        Assert.NotEqual(normalFree[0], slowCompute.QueueFree[0]);
        Assert.Equal(SchedulerSweep.RunCase(cases[2], Small, slowCompute).TtftGrowth, rows[2].TtftGrowth);
        Assert.Equal(SchedulerSweep.RunCase(cases[0], Small, new BaseLoad(normal, normalFree)).TtftGrowth, rows[0].TtftGrowth);
    }

    [Fact]
    public void Every_number_lands_in_its_own_column()
    {
        // Distinct values everywhere, so a swapped pair of columns can't pass.
        static LatencyStats L(double b) => new(b, b + 0.1, b + 0.2, [(99, b + 0.3)]);
        var metrics = new RunMetrics(1, 2, 3, 4, 5, L(10), L(20), L(30), L(40), 6, 7, 8, 9, 11, 12, 13);
        var run = new SchedulerRun([], [], metrics, 14, 15);
        var stats = new CacheStats { HitBlocks = 16, MissBlocks = 17, Evictions = 18, PeakHeld = 23 };
        var tiers = new TierStats { LoadedFromCpu = 19, MovedToCpu = 21, DroppedFromCpu = 24, CopiesDropped = 25 };
        var c = new SchedulerCase("t", 2, Pressure.CpuTier, "LRU", Speeds.Normal, 1);

        var row = SchedulerSweep.Row(c, 22, 0.5, 1.0, run, 2.5, stats, tiers);

        Assert.Equal(new SchedulerRow(c, 22, 0.5, 1.0, 0, 14, 15, 1, 3, 4, 5, 10, 10.2, 10.3, 20, 20.3, 30.3, 40, 40.3, 2.5,
            6, 7, 8, 9, 11, 0, 16, 17, 18, 23, 19, 21, 24, 25), row);
    }

    [Fact]
    public void A_sweep_stops_before_any_case_when_a_control_misses_part_as_bound()
    {
        // Two requests with the same two-block prompt, ending on a block: the scheduler computes the second's last
        // block again (vLLM's full-hit rule), so it hits one block fewer than Part A's bound.
        IReadOnlyList<TraceRequest> whole = [new(0, [1UL, 2UL], 4, 1024, 4), new(10, [1UL, 2UL], 4, 1024, 4)];
        var traces = new Dictionary<string, IReadOnlyList<TraceRequest>> { ["whole"] = whole };
        var seen = new List<SchedulerRow>();

        var e = Assert.Throws<InvalidOperationException>(() =>
            SchedulerSweep.Run(traces, [new SchedulerCase("whole", 1, Pressure.Recompute, "LRU", Speeds.Normal, 1)], seen.Add));

        Assert.Contains("whole control: 1 hits with nothing evicted, against Part A's bound of 2", e.Message);
        Assert.Empty(seen);
    }

    [Fact]
    public void A_sweep_stops_on_a_row_that_breaks_a_rule_after_handing_it_out()
    {
        // One request of 600 blocks: the whole GPU (952) runs it, so the base speed is found, but half (476) can't.
        IReadOnlyList<TraceRequest> big = [.. Small, new(4_000, [.. Enumerable.Range(0, 600).Select(k => (ulong)(5_000_000 + k))], 100 + 20, 600 * 512 + 100, 20)];
        var traces = new Dictionary<string, IReadOnlyList<TraceRequest>> { ["big"] = big };
        var seen = new List<SchedulerRow>();

        var e = Assert.Throws<InvalidOperationException>(() => SchedulerSweep.Run(traces,
            [new SchedulerCase("big", 1, Pressure.Recompute, "LRU", Speeds.Normal, 1), new SchedulerCase("big", 1, Pressure.Recompute, "LRU", Speeds.Normal, 0.5)],
            seen.Add));

        Assert.Contains("skipped rule broken, 1 skipped for blocks", e.Message);
        Assert.Equal([1.0, 0.5], seen.Select(r => r.Case.GpuShare));
    }

    [Fact]
    public void Bad_input_is_refused()
    {
        var c = new SchedulerCase("missing", 1, Pressure.Recompute, "LRU", Speeds.Normal, 1);
        Assert.Throws<ArgumentException>(() => SchedulerSweep.Run(Traces, [c]));
        Assert.Throws<ArgumentNullException>(() => SchedulerSweep.Run(null!, [c]));
        Assert.Throws<ArgumentNullException>(() => SchedulerSweep.Run(Traces, null!));
        var free = new Dictionary<long, double> { [0] = 1 };
        Assert.Throws<ArgumentNullException>(() => SchedulerSweep.RunCase(null!, Small, new BaseLoad(1, free)));
        Assert.Throws<ArgumentNullException>(() => SchedulerSweep.RunCase(c, null!, new BaseLoad(1, free)));
        Assert.Throws<ArgumentNullException>(() => SchedulerSweep.RunCase(c, Small, null!));
        Assert.Throws<ArgumentOutOfRangeException>(() => SchedulerSweep.RunCase(c, Small, new BaseLoad(0, free)));
    }
}
