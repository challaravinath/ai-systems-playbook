using KvCache.Blocks;
using KvCache.Eviction;
using KvCache.Scheduling;
using KvCache.Traces;

namespace KvCache.Tests.Scheduling;

public class SchedulerReplayTests
{
    private const int Bs = 4;
    private static readonly CostModel Cost = new(ModelProfile.Llama3_8B, HardwareProfile.A100Sxm80GB);
    private static readonly SchedulerOptions Options = new(64, 4, false, PreemptionMode.Recompute);

    // A trace request with the given full-block keys, prompt tail and output.
    private static TraceRequest T(long atMs, ulong[] keys, int tail, int output) =>
        new(atMs, keys, tail + output, keys.Length * Bs + tail, output);

    private static PrefixCache Cache(int blocks) => new(blocks, Bs, new LruPolicy());

    private static readonly List<TraceRequest> Three =
    [
        T(0, [1, 2], 1, 3),
        T(10, [1, 2, 3], 2, 2),
        T(15, [1], 3, 5),
    ];

    [Fact]
    public void A_trace_runs_in_order_with_its_arrival_times_and_trace_positions_as_ids()
    {
        var run = SchedulerReplay.Run(Cache(16), Cost, Options, Three);

        Assert.Equal([0L, 1L, 2L], run.Requests.Select(r => r.Id));
        Assert.Equal([0L, 10L, 15L], run.Requests.Select(r => r.ArrivalMs));
        Assert.Equal([9, 14, 7], run.Requests.Select(r => r.PromptTokens));
        Assert.All(run.Requests, r => Assert.Equal(RequestState.Finished, r.State));
        Assert.Equal((0, 0), (run.SkippedForBlocks, run.SkippedForBudget));
        Assert.Equal(3, run.Metrics.Completed);
    }

    [Fact]
    public void The_runner_adds_nothing_to_a_direct_run_of_the_scheduler()
    {
        var run = SchedulerReplay.Run(Cache(16), Cost, Options, Three);

        var steps = new List<StepRecord>();
        var direct = new Scheduler(Cache(16), Cost, Options) { OnStep = steps.Add }
            .Run(Three.Select((t, i) => SimRequest.From(i, t, Bs)).ToList());

        Assert.Equal(steps, run.Steps);
        for (int i = 0; i < direct.Count; i++)
            Assert.Equal(direct[i].TokenTimesMs, run.Requests[i].TokenTimesMs);
        var metrics = RunMetrics.From(direct, steps, [99]);
        Assert.Equal((metrics.Completed, metrics.DurationMs, metrics.TtftMs.Mean, metrics.ItlMs.Percentiles[0]),
            (run.Metrics.Completed, run.Metrics.DurationMs, run.Metrics.TtftMs.Mean, run.Metrics.ItlMs.Percentiles[0]));
    }

    [Theory]
    [InlineData(1, new long[] { 0, 10, 15 })]
    [InlineData(2, new long[] { 0, 5, 7 })]
    [InlineData(4, new long[] { 0, 2, 3 })]
    [InlineData(2.5, new long[] { 0, 4, 6 })]
    [InlineData(0.5, new long[] { 0, 20, 30 })]
    public void Replayed_faster_divides_arrival_times_rounding_down_to_whole_ms(double speedUp, long[] arrivals)
    {
        var run = SchedulerReplay.Run(Cache(16), Cost, Options, Three, speedUp);

        Assert.Equal(arrivals, run.Requests.Select(r => r.ArrivalMs));
    }

    [Fact]
    public void A_request_that_cant_fit_the_gpu_alone_is_skipped_by_part_As_rule()
    {
        // Part A counts full blocks plus private tokens (prompt tail and output) rounded up: 2 + 1 = 3 blocks, and
        // 2 + 2 = 4 blocks for the second (2 + 5 private tokens). With 3 blocks the second is skipped, although the
        // scheduler needs only 3 for it (prompt 10 plus output 3, less one token, is 12 tokens). The ids are trace
        // positions, as in Part A's replay, so the skipped one leaves a gap.
        List<TraceRequest> trace = [T(0, [1, 2], 1, 3), T(5, [1, 2], 2, 3), T(9, [1], 1, 1)];

        var run = SchedulerReplay.Run(Cache(3), Cost, Options, trace);

        Assert.Equal((1, 0), (run.SkippedForBlocks, run.SkippedForBudget));
        Assert.Equal([0L, 9L], run.Requests.Select(r => r.ArrivalMs));
        Assert.Equal([0L, 2L], run.Requests.Select(r => r.Id));
    }

    [Fact]
    public void Without_chunking_a_request_longer_than_the_budget_is_skipped_as_vllm_refuses_it()
    {
        // Prompt 9 plus output 3, minus 1: 11 tokens may have to be computed in one step.
        List<TraceRequest> trace = [T(0, [1, 2], 1, 3), T(5, [1], 1, 1)];

        var unchunked = SchedulerReplay.Run(Cache(16), Cost, new SchedulerOptions(10, 4, false, PreemptionMode.Recompute), trace);
        var exact = SchedulerReplay.Run(Cache(16), Cost, new SchedulerOptions(11, 4, false, PreemptionMode.Recompute), trace);
        var chunked = SchedulerReplay.Run(Cache(16), Cost, new SchedulerOptions(10, 4, true, PreemptionMode.Recompute), trace);

        Assert.Equal((0, 1, 1), (unchunked.SkippedForBlocks, unchunked.SkippedForBudget, unchunked.Requests.Count));
        Assert.Equal((0, 2), (exact.SkippedForBudget, exact.Requests.Count));
        Assert.Equal((0, 2), (chunked.SkippedForBudget, chunked.Requests.Count));
    }

    [Fact]
    public void Without_pre_emption_only_a_prompt_longer_than_the_budget_is_skipped()
    {
        // Without pre-emption nothing is computed again, so only the prompt must fit one step: 9 tokens.
        List<TraceRequest> trace = [T(0, [1, 2], 1, 3), T(5, [1], 1, 1)];

        var fits = SchedulerReplay.Run(Cache(16), Cost, new SchedulerOptions(9, 4, false, PreemptionMode.None), trace);
        var over = SchedulerReplay.Run(Cache(16), Cost, new SchedulerOptions(8, 4, false, PreemptionMode.None), trace);
        var swap = SchedulerReplay.Run(Cache(16), Cost, new SchedulerOptions(10, 4, false, PreemptionMode.Swap, swapBlocks: 4), trace);

        Assert.Equal((0, 2), (fits.SkippedForBudget, fits.Requests.Count));
        Assert.All(fits.Requests, r => Assert.Equal(RequestState.Finished, r.State));
        Assert.Equal((1, 1), (over.SkippedForBudget, over.Requests.Count));
        // With swap the request may come back by recompute after a fallback, so the longer rule holds.
        Assert.Equal((1, 1), (swap.SkippedForBudget, swap.Requests.Count));
    }

    [Fact]
    public void Without_pre_emption_requests_that_fit_alone_can_block_each_other_and_the_run_stops()
    {
        // Each needs 1 + 8/4 = 3 blocks by Part A's rule, so both are kept. Both start, each grows to a second block,
        // and both wait for a third the other holds.
        List<TraceRequest> trace = [T(0, [1], 0, 8), T(0, [2], 0, 8)];

        var e = Assert.Throws<InvalidOperationException>(() =>
            SchedulerReplay.Run(Cache(3), Cost, new SchedulerOptions(64, 4, false, PreemptionMode.None), trace));
        Assert.Contains("no request can make progress", e.Message);
    }

    [Fact]
    public void Percentiles_default_to_vllms_99_and_can_be_chosen()
    {
        var byDefault = SchedulerReplay.Run(Cache(16), Cost, Options, Three);
        var chosen = SchedulerReplay.Run(Cache(16), Cost, Options, Three, percentiles: [50, 90]);

        Assert.Equal([99.0], byDefault.Metrics.TtftMs.Percentiles.Select(p => p.Percentile));
        Assert.Equal([50.0, 90.0], chosen.Metrics.TtftMs.Percentiles.Select(p => p.Percentile));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void A_speed_up_must_be_a_positive_finite_number(double speedUp)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => SchedulerReplay.Run(Cache(16), Cost, Options, Three, speedUp));
    }

    [Fact]
    public void Missing_arguments_are_refused()
    {
        Assert.Throws<ArgumentNullException>(() => SchedulerReplay.Run(null!, Cost, Options, Three));
        Assert.Throws<ArgumentNullException>(() => SchedulerReplay.Run(Cache(16), null!, Options, Three));
        Assert.Throws<ArgumentNullException>(() => SchedulerReplay.Run(Cache(16), Cost, null!, Three));
        Assert.Throws<ArgumentNullException>(() => SchedulerReplay.Run(Cache(16), Cost, Options, null!));
    }
}
