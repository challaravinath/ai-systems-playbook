using System.Runtime.CompilerServices;
using VectorSearch.Experiments;

namespace VectorSearch.Tests;

public class TimingTests
{
    [Fact]
    public void Steady_needs_a_previous_batch()
    {
        Assert.False(Timing.IsSteady(double.NaN, 1.0, 5, 5));
    }

    [Fact]
    public void Steady_when_two_batches_agree_and_nothing_was_compiled()
    {
        Assert.True(Timing.IsSteady(1.00, 1.04, 5, 5));
        Assert.True(Timing.IsSteady(1.00, 0.96, 5, 5));
    }

    [Fact]
    public void Not_steady_while_the_JIT_is_still_compiling()
    {
        Assert.False(Timing.IsSteady(1.00, 1.00, 5, 6));
    }

    [Fact]
    public void Not_steady_when_batches_differ_by_more_than_the_tolerance()
    {
        Assert.False(Timing.IsSteady(1.00, 1.10, 5, 5));
        Assert.False(Timing.IsSteady(1.00, 0.90, 5, 5));
    }

    [Fact]
    public void Warm_up_runs_past_a_slow_start()
    {
        // On a test clock: queries take 3 ms for the first 600 ms, while the JIT keeps compiling, then 1 ms,
        // like code that gets recompiled optimized. No wall time, so a busy machine cannot change the result.
        //   batch 1: 84 queries at 3 ms (0-252 ms), no previous batch
        //   batch 2: 84 at 3 ms (252-504), same mean but the JIT compiled
        //   batch 3: 32 at 3 ms, then 154 at 1 ms (504-754), mean 1.34, the JIT compiled
        //   batch 4: 250 at 1 ms (754-1004), mean 1.00, 26% below batch 3
        //   batch 5: 250 at 1 ms (1004-1254), mean 1.00: steady
        var clock = new TestClock();
        long compiled = 0;
        var w = Timing.WarmUntilSteady(
            _ =>
            {
                bool slow = clock.Ms < 600;
                if (slow) compiled++;
                clock.Ms += slow ? 3 : 1;
                return [];
            },
            queries: 10, clock, () => compiled);
        Assert.True(w.Steady);
        Assert.Equal(5, w.Batches);
        Assert.Equal(1.0, w.LastMeanMs, 9);
        Assert.Equal(1.254, w.Seconds, 9);
    }

    [Fact]
    public void Warm_up_is_not_steady_while_the_JIT_keeps_compiling()
    {
        // Every query takes 1 ms, but a method is compiled in every batch: never steady, all batches run.
        var clock = new TestClock();
        long compiled = 0;
        var w = Timing.WarmUntilSteady(_ => { compiled++; clock.Ms += 1; return []; }, queries: 3, clock, () => compiled);
        Assert.False(w.Steady);
        Assert.Equal(Timing.MaxBatches, w.Batches);
        Assert.Equal(1.0, w.LastMeanMs, 9);
    }

    [Fact]
    public void The_JIT_counter_counts_a_new_compile()
    {
        long before = Timing.CompiledMethods();
        Assert.Equal(42, NotCalledBefore());
        Assert.True(Timing.CompiledMethods() > before);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    static int NotCalledBefore() => 42;

    [Fact]
    public void Warm_up_wraps_around_the_queries()
    {
        var seen = new HashSet<int>();
        Timing.WarmUntilSteady(q => { seen.Add(q); return []; }, queries: 3);
        Assert.Equal([0, 1, 2], seen.Order());
    }

    [Fact]
    public void Repeats_alternate_the_order_of_the_searches()
    {
        Assert.Equal([0, 1, 2], Timing.Order(3, 0));
        Assert.Equal([2, 1, 0], Timing.Order(3, 1));
        Assert.Equal([0, 1, 2], Timing.Order(3, 2));
    }

    [Fact]
    public void Interleaved_times_every_search_every_repeat()
    {
        var runs = Timing.Interleaved([_ => [], _ => []], timedQueries: 4);
        Assert.Equal(2, runs.Length);
        Assert.All(runs, r => Assert.Equal(ExperimentSettings.Repeats, r.Length));
        Assert.All(runs.SelectMany(r => r), s => Assert.Equal(4, s.Count));
    }

    [Fact]
    public void Bad_arguments_throw()
    {
        Assert.Throws<ArgumentNullException>(() => Timing.WarmUntilSteady(null!, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => Timing.WarmUntilSteady(_ => [], 0));
    }

    [Fact]
    public void IVF_cost_is_time_per_distance_over_exact_time_per_vector()
    {
        // 30 ms for 1,000,000 distances is 30 ns each; exact at 30 ns per vector gives 1.
        Assert.Equal(1.0, IvfExperiment.CostVsExact(30, 1_000_000, 30), 9);
        Assert.Equal(6.0, IvfExperiment.CostVsExact(180, 1_000_000, 30), 9);
    }

    [Fact]
    public void IVF_cost_check_passes_a_healthy_run_and_stops_a_slow_one()
    {
        IvfExperiment.RequireNearExactCost(1.2, "test");
        IvfExperiment.RequireNearExactCost(IvfExperiment.MaxCostVsExact, "test");
        Assert.Throws<InvalidOperationException>(() => IvfExperiment.RequireNearExactCost(1.95, "test"));
        var e = Assert.Throws<InvalidOperationException>(() => IvfExperiment.RequireNearExactCost(6.0, "nlist 256, nprobe 1"));
        Assert.Contains("nlist 256, nprobe 1", e.Message);
        Assert.Throws<InvalidOperationException>(() => IvfExperiment.RequireNearExactCost(double.NaN, "test"));
    }

    /// <summary>A clock that moves only when a test moves it, in whole milliseconds.</summary>
    sealed class TestClock : TimeProvider
    {
        public long Ms;
        public override long TimestampFrequency => 1000;
        public override long GetTimestamp() => Ms;
    }
}
