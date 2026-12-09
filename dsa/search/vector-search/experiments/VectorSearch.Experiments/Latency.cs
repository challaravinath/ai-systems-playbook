using System.Diagnostics;

namespace VectorSearch.Experiments;

/// <summary>Mean and percentiles of per-query times, in milliseconds.</summary>
public readonly record struct LatencySummary(double Mean, double P50, double P95, double P99, int Count);

/// <summary>
/// Times every query on its own, so the report can show the slow tail (p95, p99) and not only the mean.
/// A mean hides the slow queries; a service is judged by its slow ones.
///
/// Percentile by the nearest-rank method (ours, named so the numbers can be checked): sort the n times;
/// the p-th percentile is the value at rank ceil(p/100 × n), counting from 1. With 1,000 queries, p99 is the
/// 990th fastest; with 200, it is the 198th, so it rests on only 3 slower queries. Say how many were timed.
/// </summary>
public static class Latency
{
    /// <summary>
    /// Runs <paramref name="search"/> for queries 0..warmUp-1 untimed, then for queries 0..count-1 timed one by
    /// one with Stopwatch timestamps. Returns each query's time in ms.
    /// </summary>
    public static double[] Measure(Func<int, Neighbor[]> search, int warmUp, int count)
    {
        ArgumentNullException.ThrowIfNull(search);
        if (warmUp < 0) throw new ArgumentOutOfRangeException(nameof(warmUp), warmUp, "Must not be negative.");
        if (count < 1) throw new ArgumentOutOfRangeException(nameof(count), count, "Must be at least 1.");
        for (int q = 0; q < warmUp; q++) search(q);
        var ms = new double[count];
        for (int q = 0; q < count; q++)
        {
            long start = Stopwatch.GetTimestamp();
            search(q);
            ms[q] = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        }
        return ms;
    }

    public static LatencySummary Summarize(ReadOnlySpan<double> ms)
    {
        if (ms.IsEmpty) throw new ArgumentException("No times.", nameof(ms));
        var sorted = ms.ToArray();
        Array.Sort(sorted);
        double sum = 0;
        foreach (double t in sorted) sum += t;
        return new LatencySummary(sum / sorted.Length, Percentile(sorted, 50), Percentile(sorted, 95), Percentile(sorted, 99), sorted.Length);
    }

    /// <summary>Nearest rank on an already sorted array: the value at rank ceil(p/100 × n).</summary>
    internal static double Percentile(double[] sorted, double p)
    {
        if (sorted.Length == 0) throw new ArgumentException("No times.", nameof(sorted));
        if (p <= 0 || p > 100) throw new ArgumentOutOfRangeException(nameof(p), p, "Must be in (0, 100].");
        int rank = (int)Math.Ceiling(p / 100 * sorted.Length);
        return sorted[Math.Clamp(rank, 1, sorted.Length) - 1];
    }
}
