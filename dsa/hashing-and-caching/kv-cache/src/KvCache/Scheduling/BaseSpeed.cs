namespace KvCache.Scheduling;

/// <summary>
/// Finds the base speed for a replay on one GPU: the fastest speed at which the GPU keeps up with the trace. A trace
/// recorded on a cluster can be more than one simulated GPU can serve at its own speed, so it is replayed slower, and
/// heavier loads are then set relative to this base.
/// <para>
/// Keeping up is decided by a rule fixed before any result was seen: the requests in the last quarter of the trace,
/// by arrival, wait at most <see cref="MaxWaitGrowth"/> times as long for their first token as those in the first
/// quarter (median of each). A growing queue makes later requests wait longer and longer, so this tests whether the
/// wait rises with arrival order. The factor of 2 is this project's choice, not a published threshold.
/// </para>
/// <para>
/// Its limits. It assumes the load is about even across the trace: a burst at the start makes the first quarter
/// wait long too and can hide a growing queue, and light traffic at the end can do the same. It tells overloaded
/// from not, not how badly: when the queue grows from the start, the medians sit near the 1/8 and 7/8 points of the
/// trace, so the ratio levels off below 7 however heavy the load. And growth smaller than the factor allows passes,
/// which matters most for short traces.
/// </para>
/// </summary>
public static class BaseSpeed
{
    /// <summary>How much longer the last quarter may wait than the first and still count as keeping up.</summary>
    public const double MaxWaitGrowth = 2;

    /// <summary>The finest tolerance the search takes; much finer and the two ends of the range can't be told apart.</summary>
    public const double MinTolerance = 1e-9;

    /// <summary>
    /// The median wait for the first token of the last quarter of the finished requests, by arrival, over that of the
    /// first quarter. Each quarter is a quarter of the count, rounded down, so with a count not divisible by 4 the
    /// requests in the middle are in neither.
    /// </summary>
    public static double WaitGrowth(IReadOnlyList<SimRequest> requests)
    {
        ArgumentNullException.ThrowIfNull(requests);
        var done = requests.Where(r => r.State == RequestState.Finished).OrderBy(r => r.ArrivalMs).ThenBy(r => r.Id).ToList();
        if (done.Count < 4)
            throw new ArgumentException($"Only {done.Count} finished requests; at least 4 are needed for quarters.", nameof(requests));

        int quarter = done.Count / 4;
        double first = MedianWait(done.Take(quarter));
        double last = MedianWait(done.Skip(done.Count - quarter));
        if (first == 0)
            return last == 0 ? 1 : double.PositiveInfinity;
        return last / first;
    }

    /// <summary>Whether a run kept up with its trace, by the rule above.</summary>
    public static bool KeepsUp(IReadOnlyList<SimRequest> requests) => WaitGrowth(requests) <= MaxWaitGrowth;

    /// <summary>
    /// The fastest speed between <paramref name="slow"/> (which must keep up) and <paramref name="fast"/> (which must
    /// not) at which <paramref name="keepsUp"/> holds, found by halving the range in proportion until the two ends
    /// are within <paramref name="tolerance"/> of each other; the slower end is returned. This assumes a faster replay
    /// never makes keeping up easier, which a scheduler doesn't strictly guarantee, so report the speeds around it.
    /// </summary>
    public static double Find(Func<double, bool> keepsUp, double slow, double fast, double tolerance = 0.01)
    {
        ArgumentNullException.ThrowIfNull(keepsUp);
        if (!double.IsFinite(slow) || slow <= 0)
            throw new ArgumentOutOfRangeException(nameof(slow), slow, "The slow end must be a positive speed.");
        if (!double.IsFinite(fast) || fast <= slow)
            throw new ArgumentOutOfRangeException(nameof(fast), fast, "The fast end must be faster than the slow end.");
        if (!double.IsFinite(tolerance) || tolerance < MinTolerance)
            throw new ArgumentOutOfRangeException(nameof(tolerance), tolerance, $"The tolerance must be at least {MinTolerance}.");
        if (!keepsUp(slow))
            throw new ArgumentException($"The GPU doesn't keep up even at speed {slow}; no base speed in the range.", nameof(slow));
        if (keepsUp(fast))
            throw new ArgumentException($"The GPU keeps up even at speed {fast}; the base speed is faster than the range.", nameof(fast));

        while (fast / slow > 1 + tolerance)
        {
            double middle = Math.Sqrt(slow) * Math.Sqrt(fast);
            if (keepsUp(middle))
                slow = middle;
            else
                fast = middle;
        }
        return slow;
    }

    private static double MedianWait(IEnumerable<SimRequest> requests) =>
        RunMetrics.Summarize([.. requests.Select(r => r.TokenTimesMs[0] - r.ArrivalMs)], []).Median;
}
