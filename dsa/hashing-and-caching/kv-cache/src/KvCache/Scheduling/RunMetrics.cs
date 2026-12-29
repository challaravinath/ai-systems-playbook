namespace KvCache.Scheduling;

/// <summary>
/// Mean, standard deviation, median and chosen percentiles of a set of latencies, in milliseconds, computed as
/// vLLM's benchmark does with numpy: np.mean, np.std (over the whole set), np.median, and np.percentile with its
/// default linear method. An empty set gives zeros, as vLLM's does.
/// </summary>
public readonly record struct LatencyStats(double Mean, double Std, double Median, IReadOnlyList<(double Percentile, double Value)> Percentiles);

/// <summary>
/// What a finished run measured, with vLLM's benchmark definitions (vllm/benchmarks/serve.py and lib/utils.py at
/// the main branch, read in December 2026). Latencies count finished requests only, as the benchmark counts only successful ones:
/// time to first token (TTFT) from arrival to the first token; time per output token (TPOT), "(latency - ttft) /
/// (output_len - 1)", only for requests writing more than one token; inter-token latency (ITL), every gap between a
/// request's consecutive tokens, pooled over all requests; end-to-end (E2E) from arrival to the last token.
/// Throughput divides finished requests and their output tokens by the run's length, from the clock's zero to the end
/// of the last step: vLLM starts its benchmark clock before sending, then sends each request at its own time after
/// that start, so a wait before the first request counts too; the scheduler's clock also starts at zero. The rest counts what memory pressure cost: pre-emptions, swaps, blocks copied, tokens
/// computed again after a recompute pre-emption (per request, not every redo in the system), and the work done by
/// requests that were then cancelled.
/// </summary>
public sealed record RunMetrics(
    int Completed,
    int Cancelled,
    double DurationMs,
    double RequestsPerSecond,
    double OutputTokensPerSecond,
    LatencyStats TtftMs,
    LatencyStats TpotMs,
    LatencyStats ItlMs,
    LatencyStats E2eMs,
    int Preemptions,
    int SwappedOut,
    int SwappedIn,
    long BlocksCopied,
    long RecomputedTokens,
    long CancelledComputedTokens,
    long CancelledGeneratedTokens)
{
    /// <summary>Measures a run from its requests, every one finished or cancelled, and its steps.</summary>
    public static RunMetrics From(IReadOnlyList<SimRequest> requests, IReadOnlyList<StepRecord> steps, IReadOnlyList<double> percentiles)
    {
        ArgumentNullException.ThrowIfNull(requests);
        ArgumentNullException.ThrowIfNull(steps);
        if (requests.FirstOrDefault(r => r.State is not (RequestState.Finished or RequestState.Cancelled)) is { } live)
            throw new ArgumentException($"Request {live.Id} is {live.State}; the run hasn't ended.", nameof(requests));

        var done = requests.Where(r => r.State == RequestState.Finished).ToList();
        var cancelled = requests.Where(r => r.State == RequestState.Cancelled).ToList();
        double duration = steps.Count == 0 ? 0 : steps.Max(s => s.EndMs);
        double seconds = duration / 1000;

        var ttft = done.Select(r => r.TokenTimesMs[0] - r.ArrivalMs).ToList();
        var e2e = done.Select(r => r.TokenTimesMs[^1] - r.ArrivalMs).ToList();
        var tpot = done.Where(r => r.TokenTimesMs.Count > 1)
            .Select(r => ((r.TokenTimesMs[^1] - r.ArrivalMs) - (r.TokenTimesMs[0] - r.ArrivalMs)) / (r.TokenTimesMs.Count - 1)).ToList();
        var itl = done.SelectMany(r => r.TokenTimesMs.Zip(r.TokenTimesMs.Skip(1), (a, b) => b - a)).ToList();

        return new RunMetrics(
            done.Count,
            cancelled.Count,
            duration,
            seconds > 0 ? done.Count / seconds : 0,
            seconds > 0 ? done.Sum(r => (long)r.GeneratedTokens) / seconds : 0,
            Summarize(ttft, percentiles),
            Summarize(tpot, percentiles),
            Summarize(itl, percentiles),
            Summarize(e2e, percentiles),
            steps.Sum(s => s.Preempted),
            steps.Sum(s => s.SwappedOut),
            steps.Sum(s => s.SwappedIn),
            steps.Sum(s => (long)s.BlocksCopied),
            requests.Sum(r => (long)r.RecomputedTokens),
            cancelled.Sum(r => (long)r.ComputedTokens),
            cancelled.Sum(r => (long)r.GeneratedTokens));
    }

    /// <summary>Summarizes values as numpy would; percentiles from 0 to 100.</summary>
    public static LatencyStats Summarize(IReadOnlyList<double> values, IReadOnlyList<double> percentiles)
    {
        ArgumentNullException.ThrowIfNull(values);
        ArgumentNullException.ThrowIfNull(percentiles);
        foreach (var p in percentiles)
            if (!(p >= 0 && p <= 100))
                throw new ArgumentOutOfRangeException(nameof(percentiles), p, "Percentiles go from 0 to 100.");
        if (values.Count == 0)
            return new LatencyStats(0, 0, 0, [.. percentiles.Select(p => (p, 0.0))]);

        var sorted = values.Order().ToArray();
        double mean = sorted.Average();
        double std = Math.Sqrt(sorted.Sum(v => (v - mean) * (v - mean)) / sorted.Length);
        return new LatencyStats(mean, std, Percentile(sorted, 50), [.. percentiles.Select(p => (p, Percentile(sorted, p)))]);
    }

    // numpy's default "linear" method: the value at rank p/100 * (n - 1), between the two nearest ranks.
    private static double Percentile(double[] sorted, double p)
    {
        double rank = p / 100 * (sorted.Length - 1);
        int lo = (int)Math.Floor(rank), hi = (int)Math.Ceiling(rank);
        return sorted[lo] + (sorted[hi] - sorted[lo]) * (rank - lo);
    }
}
