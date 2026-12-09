namespace VectorSearch.Experiments;

/// <summary>
/// How every index is timed, so IVF, HNSW and exact search are measured the same way: the first TimedQueries
/// queries, one at a time, on one thread pinned to a fastest-class core (CpuPin), WarmUp untimed queries
/// first, each query timed on its own (Latency), Repeats repeats. Reported: medians over the repeats, and
/// spread = (max - min) / median of the mean.
/// </summary>
public static class Timing
{
    /// <summary>Repeats of one search, already pinned by the caller.</summary>
    public static LatencySummary[] Repeat(Func<int, Neighbor[]> search, int timedQueries)
    {
        var runs = new LatencySummary[ExperimentSettings.Repeats];
        for (int r = 0; r < runs.Length; r++)
            runs[r] = Latency.Summarize(Latency.Measure(search, ExperimentSettings.WarmUp, timedQueries));
        return runs;
    }

    /// <summary>Repeats of one search on a pinned thread.</summary>
    public static LatencySummary[] RepeatPinned(Func<int, Neighbor[]> search, int timedQueries)
    {
        LatencySummary[] runs = [];
        CpuPin.RunPinned(() => runs = Repeat(search, timedQueries));
        return runs;
    }

    /// <summary>Mean ms per query of one timed pass (no repeats).</summary>
    public static double MeanPerQuery(Func<int, Neighbor[]> search, int timedQueries) =>
        Latency.Summarize(Latency.Measure(search, ExperimentSettings.WarmUp, timedQueries)).Mean;

    public static double Median(double[] xs)
    {
        var s = xs.Order().ToArray();
        return s.Length % 2 == 1 ? s[s.Length / 2] : (s[s.Length / 2 - 1] + s[s.Length / 2]) / 2;
    }

    public static double Spread(double[] xs) => (xs.Max() - xs.Min()) / Median(xs);

    /// <summary>The median of one statistic over the repeats.</summary>
    public static double Median(LatencySummary[] runs, Func<LatencySummary, double> pick) => Median(runs.Select(pick).ToArray());

    /// <summary>" *" when the spread is above the limit, so a noisy row stands out in the report.</summary>
    public static string Flag(double spread) => spread > ExperimentSettings.SpreadLimit ? " *" : "";
}
