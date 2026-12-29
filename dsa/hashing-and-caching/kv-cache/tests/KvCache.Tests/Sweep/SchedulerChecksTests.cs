using KvCache.Sweep;
using KvCache.Traces;

namespace KvCache.Tests.Sweep;

public class SchedulerChecksTests
{
    // A healthy recompute row: everything finished, nothing skipped or swapped, under the GPU, first starts found no
    // more than the GPU hit (some hits are returns after a pre-emption).
    private static SchedulerRow Healthy(Pressure pressure = Pressure.Recompute, double load = 2) => new(
        new SchedulerCase("t", load, pressure, "LRU", Speeds.Normal, 1), GpuBlocks: 952, BaseSpeed: 0.2, Speed: 0.2 * load,
        Requests: 100, SkippedForBlocks: 0, SkippedForBudget: 0, Completed: 100,
        DurationMs: 1, RequestsPerSecond: 1, OutputTokensPerSecond: 1,
        TtftMeanMs: 1, TtftMedianMs: 1, TtftP99Ms: 1, TpotMeanMs: 1, TpotP99Ms: 1, ItlP99Ms: 1, E2eMeanMs: 1, E2eP99Ms: 1,
        TtftGrowth: 3, Preemptions: 5, SwappedOut: 0, SwappedIn: 0, BlocksCopied: 0, RecomputedTokens: 10,
        FoundAtFirstStart: 40 * 512, HitBlocks: 50, MissBlocks: 70, Evictions: 9, PeakHeld: 952,
        LoadedFromCpu: 0, MovedToCpu: 0, DroppedFromCpu: 0, CopiesDropped: 0);

    [Fact]
    public void A_healthy_row_has_no_problems()
    {
        Assert.Empty(SchedulerChecks.Problems(Healthy()));
        Assert.Empty(SchedulerChecks.Problems(Healthy(Pressure.Swap) with { SwappedOut = 3, SwappedIn = 3, BlocksCopied = 12 }));
        // First starts can find blocks loaded from the CPU as well as GPU hits: 50 + 4.
        Assert.Empty(SchedulerChecks.Problems(Healthy(Pressure.CpuTier) with { LoadedFromCpu = 4, MovedToCpu = 20, BlocksCopied = 4, FoundAtFirstStart = 54 * 512 }));
        Assert.Empty(SchedulerChecks.Problems(Healthy(Pressure.CpuTier) with { LoadedFromCpu = 4, MovedToCpu = 20, BlocksCopied = 4, DroppedFromCpu = 16, CopiesDropped = 1, FoundAtFirstStart = 54 * 512 }));
        // Charged, the moves down are copies too: 4 + 20.
        Assert.Empty(SchedulerChecks.Problems(Healthy(Pressure.CpuTierCharged) with { LoadedFromCpu = 4, MovedToCpu = 20, BlocksCopied = 24 }));
    }

    public static TheoryData<string, SchedulerRow> Broken => new()
    {
        { "finished", Healthy() with { Completed = 99 } },
        { "skipped", Healthy() with { SkippedForBlocks = 1 } },
        { "skipped", Healthy() with { SkippedForBudget = 1 } },
        { "swap", Healthy() with { SwappedOut = 1, SwappedIn = 1 } },
        { "swap", Healthy() with { SwappedIn = 1 } },
        { "swap", Healthy(Pressure.Swap) with { SwappedOut = 3, SwappedIn = 2 } },
        { "swap", Healthy(Pressure.Swap) with { Preemptions = 2, SwappedOut = 3, SwappedIn = 3 } },
        { "held", Healthy() with { PeakHeld = 953 } },
        { "recomputed", Healthy() with { Preemptions = 0, FoundAtFirstStart = 50 * 512 } },
        { "tier", Healthy() with { LoadedFromCpu = 1 } },
        { "tier", Healthy() with { DroppedFromCpu = 1 } },
        { "tier", Healthy() with { CopiesDropped = 1 } },
        { "tier", Healthy(Pressure.Swap) with { MovedToCpu = 1 } },
        { "moved", Healthy(Pressure.CpuTier) with { LoadedFromCpu = 4, MovedToCpu = 20, BlocksCopied = 4, DroppedFromCpu = 17 } },
        { "copied", Healthy() with { BlocksCopied = 1 } },
        { "copied", Healthy(Pressure.Swap) with { BlocksCopied = 1 } },
        { "copied", Healthy(Pressure.CpuTier) with { LoadedFromCpu = 4, MovedToCpu = 20, BlocksCopied = 24 } },
        { "copied", Healthy(Pressure.CpuTierCharged) with { LoadedFromCpu = 4, MovedToCpu = 20, BlocksCopied = 4 } },
        { "found", Healthy() with { FoundAtFirstStart = 51 * 512 } },
        { "found", Healthy() with { Preemptions = 0, RecomputedTokens = 0, FoundAtFirstStart = 49 * 512 } },
        { "found", Healthy(Pressure.CpuTier) with { LoadedFromCpu = 4, MovedToCpu = 4, BlocksCopied = 4, FoundAtFirstStart = 55 * 512 } },
        { "keeps up", Healthy(load: 1) with { TtftGrowth = 2.5 } },
    };

    [Theory]
    [MemberData(nameof(Broken))]
    public void Each_broken_rule_is_named(string rule, SchedulerRow row)
    {
        var problems = SchedulerChecks.Problems(row);

        var problem = Assert.Single(problems);
        Assert.Contains(rule, problem);
        Assert.Contains(row.Case.ToString(), problem);
    }

    [Fact]
    public void Ttft_growth_is_held_to_the_rule_only_in_the_reference_case()
    {
        // At load 1 the reference case kept up by construction; other cases at load 1 may not, and that's a result.
        Assert.Empty(SchedulerChecks.Problems(Healthy(Pressure.Swap, load: 1) with { TtftGrowth = 9, SwappedOut = 1, SwappedIn = 1 }));
        Assert.Empty(SchedulerChecks.Problems(Healthy(load: 1) with { TtftGrowth = 2 }));
    }

    [Fact]
    public void With_room_for_everything_the_scheduler_hits_part_as_bound_exactly()
    {
        // Chained prefixes: each request continues an earlier one and adds blocks of its own.
        var trace = Enumerable.Range(0, 30).Select(i =>
        {
            ulong[] keys = [1, 2, .. Enumerable.Range(0, i % 4).Select(k => (ulong)(10 + k)), (ulong)(1000 + i)];
            return new TraceRequest(i * 50L, keys, 100 + 8, keys.Length * 512 + 100, 8);
        }).ToList();

        var control = SchedulerChecks.Control(trace);

        Assert.Equal(PrefixBound.Hits(trace), control.Bound);
        Assert.Equal(control.Bound, control.Hits);
        Assert.Equal(control.Hits * 512, control.FoundAtFirstStart);
        Assert.Equal(0, control.Evictions);
        Assert.True(control.Hits > 50, $"only {control.Hits} hits");
        Assert.Empty(SchedulerChecks.ControlProblems("chained", control));
    }

    [Fact]
    public void A_control_that_misses_the_bound_is_a_problem()
    {
        Assert.Contains("bound", Assert.Single(SchedulerChecks.ControlProblems("t", new ControlRun(9, 10, 9 * 512, 0))));
        Assert.Contains("first start", Assert.Single(SchedulerChecks.ControlProblems("t", new ControlRun(10, 10, 9 * 512, 0))));
        Assert.Contains("evictions", Assert.Single(SchedulerChecks.ControlProblems("t", new ControlRun(10, 10, 10 * 512, 1))));
    }
}
