using KvCache.Scheduling;
using KvCache.Traces;

namespace KvCache.Tests.Scheduling;

/// <summary>
/// Expected values were computed with numpy 2.5.4 (np.mean, np.std, np.median, np.percentile), as vLLM's benchmark
/// summarizes latencies, not with this code.
/// </summary>
public class RunMetricsTests
{
    // Prompt 4 (one full block, key 1), writing a token at each time given; finished at the last.
    private static SimRequest Done(long id, long arrivalMs, params double[] times)
    {
        var r = Started(id, arrivalMs, times.Length);
        foreach (var t in times)
            Write(r, t);
        r.State = RequestState.Finished;
        r.FinishMs = times[^1];
        return r;
    }

    private static SimRequest Started(long id, long arrivalMs, int output)
    {
        var r = SimRequest.From(id, new TraceRequest(arrivalMs, [1UL], output, 4, output), blockSize: 4);
        r.State = RequestState.Running;
        return r;
    }

    private static void Write(SimRequest r, double atMs)
    {
        r.ComputedTokens = r.PromptTokens + r.GeneratedTokens;
        r.WriteToken(atMs);
    }

    private static StepRecord Step(long n, double end, int preempted = 0, int swappedOut = 0, int swappedIn = 0, int copies = 0) =>
        new(n, end - 1, end, 1, 0, copies, 1, 0, 0, preempted, swappedOut, swappedIn);

    /// <summary>
    /// Three requests finish and one is cancelled:
    /// a arrives at 0 and writes at 10, 12, 15 (TTFT 10, E2E 15, TPOT 2.5, gaps 2 and 3);
    /// b arrives at 5 and writes once at 20 (TTFT 15, E2E 15, no TPOT, no gap);
    /// c arrives at 6 and writes at 20, 21, 25, 30 (TTFT 14, E2E 24, TPOT 10/3, gaps 1, 4, 5), and computed 4 tokens
    /// twice after a pre-emption;
    /// d arrives at 7, writes once at 20 and is cancelled at 22, so it counts only as cancelled.
    /// The run lasts from the clock's zero to the end of the last step (30 ms).
    /// </summary>
    [Fact]
    public void A_small_run_gives_the_numbers_worked_out_by_hand_and_by_numpy()
    {
        var a = Done(0, 0, 10, 12, 15);
        var b = Done(1, 5, 20);
        var c = Started(2, 6, 4);
        c.AddComputed(4);
        c.PreemptForRecompute();
        c.State = RequestState.Running;
        c.AddComputed(4);
        foreach (var t in new double[] { 20, 21, 25, 30 })
            Write(c, t);
        c.State = RequestState.Finished;
        c.FinishMs = 30;
        var d = Started(3, 7, 3);
        Write(d, 20);
        d.Cancel(22);
        List<StepRecord> steps = [Step(0, 10), Step(1, 12, preempted: 2, swappedOut: 1, copies: 3), Step(2, 20, swappedIn: 1, copies: 2), Step(3, 30)];

        var m = RunMetrics.From([a, b, c, d], steps, [99]);

        Assert.Equal((3, 1), (m.Completed, m.Cancelled));
        Assert.Equal(30, m.DurationMs);
        Assert.Equal(100, m.RequestsPerSecond, 9);
        Assert.Equal(8 / 0.030, m.OutputTokensPerSecond, 9);
        AssertStats(m.TtftMs, 13.0, 2.160246899469287, 14.0, 14.98);
        AssertStats(m.TpotMs, 2.916666666666667, 0.41666666666666674, 2.916666666666667, 3.325);
        AssertStats(m.ItlMs, 3.0, 1.4142135623730951, 3.0, 4.96);
        AssertStats(m.E2eMs, 18.0, 4.242640687119285, 15.0, 23.82);
        Assert.Equal((2, 1, 1, 5L), (m.Preemptions, m.SwappedOut, m.SwappedIn, m.BlocksCopied));
        Assert.Equal(4L, m.RecomputedTokens);
        Assert.Equal((4L, 1L), (m.CancelledComputedTokens, m.CancelledGeneratedTokens));
    }

    private static void AssertStats(LatencyStats s, double mean, double std, double median, double p99)
    {
        Assert.Equal(mean, s.Mean, 9);
        Assert.Equal(std, s.Std, 9);
        Assert.Equal(median, s.Median, 9);
        var (p, value) = Assert.Single(s.Percentiles);
        Assert.Equal(99, p);
        Assert.Equal(p99, value, 9);
    }

    [Fact]
    public void Summaries_match_numpy_including_the_ends_and_between_ranks()
    {
        double[] values = [32.383, 15.085, 65.093, 7.244, 53.588, 36.569, 5.8, 50.744, 3.75, 43.365, 6.986];

        var s = RunMetrics.Summarize(values, [0, 1, 25, 50, 90, 99, 99.9, 100]);

        Assert.Equal(29.146090909090912, s.Mean, 9);
        Assert.Equal(21.282298006706913, s.Std, 9);
        Assert.Equal(32.383, s.Median, 9);
        double[] expected = [3.75, 3.955, 7.115, 32.383, 53.588, 63.94250000000001, 64.97795000000002, 65.093];
        Assert.Equal([0, 1, 25, 50, 90, 99, 99.9, 100], s.Percentiles.Select(p => p.Percentile));
        Assert.All(expected.Zip(s.Percentiles), e => Assert.Equal(e.First, e.Second.Value, 9));
        // The input is not reordered.
        Assert.Equal(32.383, values[0]);
    }

    [Fact]
    public void One_value_or_none_gives_numpy_answers()
    {
        var one = RunMetrics.Summarize([7.5], [0, 50, 99, 100]);
        Assert.Equal((7.5, 0.0, 7.5), (one.Mean, one.Std, one.Median));
        Assert.All(one.Percentiles, p => Assert.Equal(7.5, p.Value));

        // vLLM: "an empty input yields zeros".
        var none = RunMetrics.Summarize([], [99]);
        Assert.Equal((0.0, 0.0, 0.0), (none.Mean, none.Std, none.Median));
        Assert.Equal(0.0, Assert.Single(none.Percentiles).Value);
    }

    [Fact]
    public void A_run_with_nothing_finished_has_zero_latency_and_throughput()
    {
        var d = Started(3, 7, 3);
        d.Cancel(8);

        var m = RunMetrics.From([d], [], [99]);

        Assert.Equal((0, 1, 0.0), (m.Completed, m.Cancelled, m.DurationMs));
        Assert.Equal((0.0, 0.0), (m.RequestsPerSecond, m.OutputTokensPerSecond));
        Assert.Equal(0.0, m.TtftMs.Mean);
    }

    [Fact]
    public void An_empty_run_measures_zeros()
    {
        var m = RunMetrics.From([], [], [99]);
        Assert.Equal((0, 0, 0.0, 0.0), (m.Completed, m.Cancelled, m.DurationMs, m.RequestsPerSecond));
    }

    [Fact]
    public void A_wait_before_the_first_arrival_counts_in_the_run_length_as_in_vllm()
    {
        // vLLM starts its clock before sending and sends each request at its own time after that start.
        var a = Done(0, 2000, 2010, 2020);

        var m = RunMetrics.From([a], [Step(0, 2010), Step(1, 4000)], [99]);

        Assert.Equal(4000, m.DurationMs);
        Assert.Equal(0.25, m.RequestsPerSecond, 9);
        Assert.Equal(0.5, m.OutputTokensPerSecond, 9);
    }

    [Fact]
    public void Bad_input_is_refused()
    {
        var a = Done(0, 0, 10);
        Assert.Throws<ArgumentNullException>(() => RunMetrics.From(null!, [], [99]));
        Assert.Throws<ArgumentNullException>(() => RunMetrics.From([a], null!, [99]));
        Assert.Throws<ArgumentOutOfRangeException>(() => RunMetrics.Summarize([1.0], [100.1]));
        Assert.Throws<ArgumentOutOfRangeException>(() => RunMetrics.Summarize([1.0], [-0.1]));
        Assert.Throws<ArgumentOutOfRangeException>(() => RunMetrics.Summarize([1.0], [double.NaN]));

        // A request still running or waiting means the run didn't end.
        var running = Started(5, 0, 2);
        Assert.Throws<ArgumentException>(() => RunMetrics.From([a, running], [Step(0, 10)], [99]));
    }
}
