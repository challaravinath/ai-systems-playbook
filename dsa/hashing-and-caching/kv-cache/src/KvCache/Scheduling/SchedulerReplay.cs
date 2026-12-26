using KvCache.Blocks;
using KvCache.Traces;

namespace KvCache.Scheduling;

/// <summary>
/// What a replay through the scheduler gave: the requests it ran, every step, the run's metrics, and the trace
/// requests it left out.
/// </summary>
public sealed record SchedulerRun(
    IReadOnlyList<SimRequest> Requests,
    IReadOnlyList<StepRecord> Steps,
    RunMetrics Metrics,
    int SkippedForBlocks,
    int SkippedForBudget);

/// <summary>
/// Replays a trace through the scheduler at its own arrival times, or replayed faster or slower. Requests that can
/// never run on their own are left out and counted first:
/// <list type="bullet">
/// <item>One that can't fit the GPU on its own, by Part A's rule (<see cref="TraceReplay.BlocksNeeded"/>), so both
/// replays run the same requests. Part A counts the prompt and the whole output; the scheduler needs one token less,
/// so every request kept fits here too, but a request one token over a block boundary is left out although the
/// scheduler could run it.</item>
/// <item>Without chunked prefill, one the scheduler can't take: with pre-emption, one whose prompt and output, less
/// one token, are more than the token budget (a request returning after a recompute must compute that much in one
/// step, and vLLM refuses such a request when it arrives); without pre-emption, one whose prompt alone is more than
/// the budget, since the prompt must be read in one step.</item>
/// </list>
/// Without pre-emption, requests that fit on their own can still block each other, each waiting for a block another
/// holds; the scheduler then stops with an error. No check before the run can rule that out, so use that mode where
/// it can't happen: one request at a time, or a GPU that holds every block.
/// <para>Each request keeps its position in the trace as its id, as in Part A's replay, so skipped requests leave
/// gaps and a run can be compared with Part A request by request.</para>
/// </summary>
public static class SchedulerReplay
{
    /// <summary>
    /// Runs the trace through a scheduler on this cache. Every arrival time is divided by <paramref name="speedUp"/>
    /// (above 1 replays faster, below 1 slower) and rounded down to a whole millisecond, which keeps the order. Latency percentiles default to
    /// vLLM's benchmark default, 99.
    /// </summary>
    public static SchedulerRun Run(
        IGrowableBlockManager cache, CostModel cost, SchedulerOptions options, IReadOnlyList<TraceRequest> trace,
        double speedUp = 1, IReadOnlyList<double>? percentiles = null)
    {
        ArgumentNullException.ThrowIfNull(cache);
        ArgumentNullException.ThrowIfNull(cost);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(trace);
        if (!double.IsFinite(speedUp) || speedUp <= 0)
            throw new ArgumentOutOfRangeException(nameof(speedUp), speedUp, "A speed-up must be a positive number.");

        bool canPreempt = options.Preemption != PreemptionMode.None;
        int skippedForBlocks = 0, skippedForBudget = 0;
        var requests = new List<SimRequest>();
        for (int i = 0; i < trace.Count; i++)
        {
            var t = trace[i];
            if (TraceReplay.BlocksNeeded(t, cache.BlockSize) > cache.Capacity)
            {
                skippedForBlocks++;
                continue;
            }
            int inOneStep = canPreempt ? t.InputTokens + t.OutputTokens - 1 : t.InputTokens;
            if (!options.ChunkedPrefill && inOneStep > options.TokenBudget)
            {
                skippedForBudget++;
                continue;
            }
            requests.Add(SimRequest.From(i, t with { TimestampMs = (long)Math.Floor(t.TimestampMs / speedUp) }, cache.BlockSize));
        }

        var steps = new List<StepRecord>();
        var ran = new Scheduler(cache, cost, options) { OnStep = steps.Add }.Run(requests);
        return new SchedulerRun(
            ran,
            steps,
            RunMetrics.From(ran, steps, percentiles ?? [99]),
            skippedForBlocks,
            skippedForBudget);
    }
}
