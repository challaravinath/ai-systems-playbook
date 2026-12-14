using System.Diagnostics;
using System.Runtime;

namespace VectorSearch.Experiments;

/// <summary>
/// How every index is timed, so IVF, HNSW and exact search are measured the same way, through one method
/// (<see cref="Interleaved"/>):
///   1. Warm-up, not pinned: each search runs in batches of at least 250 ms until two batches in a row agree
///      within 5% and the JIT compiled no new method during the batch (<see cref="WarmUntilSteady"/>).
///   2. Timing, pinned to a fastest-class core (CpuPin): the first TimedQueries queries, one at a time, WarmUp
///      untimed queries first, each query timed on its own (Latency), Repeats repeats, the order of the
///      searches reversed on every other repeat.
/// Reported: medians over the repeats, and spread = (max - min) / median of the mean.
///
/// Why a warm-up: .NET first runs a method as quickly compiled code and recompiles it optimized on a background
/// thread once it is hot, so timing starts only when the JIT compiles nothing new. It runs unpinned as a
/// precaution, so the background compile does not compete with the pinned timing thread; on 2026-12-10 an
/// unpinned warm-up did not change the slowdown, so this is a guard, not a measured fix. The 2026-12-10 slowdown (IVF at 182 ms against about 24 ms for exact search on SIFT1M) was the
/// code dynamic PGO made, not a missing warm-up; see the note in ChildRunner.cs.
/// </summary>
public static class Timing
{
    public const double SteadyTolerance = 0.05;
    public const int BatchMs = 250, MinBatchQueries = 5, MaxBatches = 40;

    /// <summary>One line for the reports, saying how the times were taken.</summary>
    public static string Method(int timedQueries) =>
        $"Time: each search first warmed up unpinned until two {BatchMs} ms batches agree within {SteadyTolerance:P0} and the JIT compiles nothing new; " +
        $"then the first {timedQueries:N0} queries, one at a time, one thread pinned to a fastest-class core at high priority, {ExperimentSettings.WarmUp} warm-up queries, " +
        $"each query timed on its own; medians over {ExperimentSettings.Repeats} repeats, alternating which search goes first; " +
        $"spread = (max - min) / median of the mean, above {ExperimentSettings.SpreadLimit:P0} marked *.";

    /// <summary>What the warm-up did: batches run, seconds, whether it reached steady, last batch mean.</summary>
    public readonly record struct WarmUp(int Batches, double Seconds, bool Steady, double LastMeanMs);

    /// <summary>
    /// Runs <paramref name="search"/> over queries 0..<paramref name="queries"/>-1 (wrapping around) in batches
    /// until <see cref="IsSteady"/>, or <see cref="MaxBatches"/> batches. Call it unpinned.
    /// </summary>
    public static WarmUp WarmUntilSteady(Func<int, Neighbor[]> search, int queries) =>
        WarmUntilSteady(search, queries, TimeProvider.System, CompiledMethods);

    /// <summary>How many methods the JIT has compiled so far, on any thread of this process.</summary>
    internal static long CompiledMethods() => JitInfo.GetCompiledMethodCount();

    /// <summary>
    /// The same, with the clock and the JIT's compiled-method count passed in, so a test can run the loop on a
    /// clock it controls instead of wall time on a machine that may be busy.
    /// </summary>
    internal static WarmUp WarmUntilSteady(Func<int, Neighbor[]> search, int queries, TimeProvider time, Func<long> compiledMethods)
    {
        ArgumentNullException.ThrowIfNull(search);
        if (queries < 1) throw new ArgumentOutOfRangeException(nameof(queries), queries, "Must be at least 1.");
        long first = time.GetTimestamp();
        double previous = double.NaN;
        int q = 0;
        for (int batch = 1; batch <= MaxBatches; batch++)
        {
            long compiledBefore = compiledMethods();
            long start = time.GetTimestamp();
            int n = 0;
            do { search(q); q = (q + 1) % queries; n++; }
            while (n < MinBatchQueries || time.GetElapsedTime(start).TotalMilliseconds < BatchMs);
            double mean = time.GetElapsedTime(start).TotalMilliseconds / n;
            if (IsSteady(previous, mean, compiledBefore, compiledMethods()))
                return new WarmUp(batch, time.GetElapsedTime(first).TotalSeconds, true, mean);
            previous = mean;
        }
        return new WarmUp(MaxBatches, time.GetElapsedTime(first).TotalSeconds, false, previous);
    }

    /// <summary>
    /// Steady: there is a previous batch, its mean and this one agree within <paramref name="tolerance"/>, and
    /// the JIT compiled no method while this batch ran.
    /// </summary>
    public static bool IsSteady(double previousMean, double mean, long compiledBefore, long compiledAfter, double tolerance = SteadyTolerance) =>
        !double.IsNaN(previousMean) && compiledAfter == compiledBefore && Math.Abs(mean - previousMean) <= tolerance * previousMean;

    /// <summary>
    /// Times each search Repeats times the same way (see the class note): warm-up unpinned, then all repeats
    /// pinned, the order of the searches reversed on every other repeat. Result: [search][repeat].
    /// </summary>
    public static LatencySummary[][] Interleaved(IReadOnlyList<Func<int, Neighbor[]>> searches, int timedQueries)
    {
        ArgumentNullException.ThrowIfNull(searches);
        for (int i = 0; i < searches.Count; i++)
        {
            var w = WarmUntilSteady(searches[i], timedQueries);
            if (!w.Steady)
                ChildRunner.Log($"warning: search {i + 1} of {searches.Count} not steady after {w.Batches} warm-up batches ({w.Seconds:F1} s); its times may include start-up code");
        }
        var runs = searches.Select(_ => new LatencySummary[ExperimentSettings.Repeats]).ToArray();
        CpuPin.RunPinned(() =>
        {
            for (int r = 0; r < ExperimentSettings.Repeats; r++)
                foreach (int i in Order(searches.Count, r))
                    runs[i][r] = Latency.Summarize(Latency.Measure(searches[i], ExperimentSettings.WarmUp, timedQueries));
        });
        return runs;
    }

    /// <summary>Repeats of one search: <see cref="Interleaved"/> with one search.</summary>
    public static LatencySummary[] RepeatPinned(Func<int, Neighbor[]> search, int timedQueries) => Interleaved([search], timedQueries)[0];

    /// <summary>Search order for a repeat: in order on even repeats, reversed on odd ones.</summary>
    internal static IEnumerable<int> Order(int count, int repeat) =>
        repeat % 2 == 0 ? Enumerable.Range(0, count) : Enumerable.Range(0, count).Reverse();

    public static double Median(double[] xs)
    {
        var s = xs.Order().ToArray();
        return s.Length % 2 == 1 ? s[s.Length / 2] : (s[s.Length / 2 - 1] + s[s.Length / 2]) / 2;
    }

    public static double Spread(double[] xs) => (xs.Max() - xs.Min()) / Median(xs);

    /// <summary>The median of one statistic over the repeats.</summary>
    public static double Median(LatencySummary[] runs, Func<LatencySummary, double> pick) => Median(runs.Select(pick).ToArray());

    /// <summary>Spread of the mean over the repeats.</summary>
    public static double Spread(LatencySummary[] runs) => Spread(runs.Select(r => r.Mean).ToArray());

    /// <summary>" *" when the spread is above the limit, so a noisy row stands out in the report.</summary>
    public static string Flag(double spread) => spread > ExperimentSettings.SpreadLimit ? " *" : "";
}
