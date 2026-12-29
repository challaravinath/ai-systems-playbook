namespace KvCache.Scheduling;

/// <summary>
/// Finds the base speed for a replay on one GPU: the fastest speed at which the GPU keeps up with the trace. A trace
/// recorded on a cluster can be more than one simulated GPU can serve at its own speed, so it is replayed slower, and
/// the sweep's loads are then set relative to this base.
/// <para>
/// Keeping up: every request's wait for its first token is divided by its own queue-free wait, from a replay so slow
/// that the trace's requests barely queue (<see cref="QueueFree"/>), and in every quarter of the trace, by arrival,
/// the median of those ratios is at most <see cref="MaxTtftGrowth"/>. A growing queue shows in the last quarter; a
/// queue that is long all along but doesn't grow, as near capacity, shows in every quarter, and a quarter of light
/// traffic can't hide a long queue in another. Each request against its own wait keeps long prompts, slow with no
/// queue at all, from reading as a queue. The factor of 2 is this project's choice, not a published threshold.
/// This rule replaced a first one, which compared the median first-token wait of the trace's last quarter with its
/// first quarter's, after a smoke run on the Mooncake traces, before the sweep's results were taken and before the
/// clock counted attention arithmetic, so these numbers are from the earlier clock: at the speed
/// the first rule chose, the conversation trace's median first-token wait was 74 to 202 seconds in every eighth of the
/// trace with 40 to 127 requests waiting, against 5 to 6 seconds at half that speed. The queue was long all along
/// without growing, which the first rule can't see.
/// </para>
/// <para>
/// Its limits. The slow replay keeps the trace's own bursts (requests recorded at the same time still arrive
/// together), so a request's queue-free wait can include a burst's queue: at speed 0.001 the Mooncake traces still had
/// up to 27 (conversation) and 43 (tool agent) requests waiting, with some waiting in 6.5% of steps. The request then
/// waits that long in both runs, and the ratio counts only the extra (the counts are from the same earlier clock). A
/// median passes a quarter where up to half the requests wait long, so a tail of long waits needs the p99 columns.
/// </para>
/// </summary>
public static class BaseSpeed
{
    /// <summary>How many times its queue-free wait a quarter's median request may wait and still count as keeping up.</summary>
    public const double MaxTtftGrowth = 2;

    /// <summary>The finest tolerance the search takes; much finer and the two ends of the range can't be told apart.</summary>
    public const double MinTolerance = 1e-9;

    /// <summary>Each finished request's wait for its first token, by id: run it on a replay slow enough to barely queue.</summary>
    public static IReadOnlyDictionary<long, double> QueueFree(IReadOnlyList<SimRequest> slowRun)
    {
        ArgumentNullException.ThrowIfNull(slowRun);
        var waits = slowRun.Where(r => r.State == RequestState.Finished).ToDictionary(r => r.Id, Wait);
        if (waits.Count == 0)
            throw new ArgumentException("No finished requests.", nameof(slowRun));
        if (waits.Values.Any(w => !(w > 0)))
            throw new ArgumentException("A queue-free wait must be a positive time.", nameof(slowRun));
        return waits;
    }

    /// <summary>
    /// The largest median, over the four quarters of the finished requests by arrival, of each request's wait for its
    /// first token over its own queue-free wait. Quarters are a quarter of the count, rounded down, the last taken from
    /// the end, so with a count not divisible by 4 the 1 to 3 requests between the third quarter and the last are in none.
    /// </summary>
    public static double TtftGrowth(IReadOnlyList<SimRequest> requests, IReadOnlyDictionary<long, double> queueFree)
    {
        ArgumentNullException.ThrowIfNull(requests);
        ArgumentNullException.ThrowIfNull(queueFree);
        var done = requests.Where(r => r.State == RequestState.Finished).OrderBy(r => r.ArrivalMs).ThenBy(r => r.Id).ToList();
        if (done.Count < 4)
            throw new ArgumentException($"Only {done.Count} finished requests; at least 4 are needed for quarters.", nameof(requests));
        double Ratio(SimRequest r) => queueFree.TryGetValue(r.Id, out double free)
            ? Wait(r) / free
            : throw new ArgumentException($"Request {r.Id} has no queue-free wait.", nameof(queueFree));

        int quarter = done.Count / 4;
        return new[] { 0, quarter, 2 * quarter, done.Count - quarter }
            .Max(start => RunMetrics.Summarize([.. done.Skip(start).Take(quarter).Select(Ratio)], []).Median);
    }

    /// <summary>Whether a run kept up with its trace: in no quarter is the median request slowed more than twice.</summary>
    public static bool KeepsUp(IReadOnlyList<SimRequest> requests, IReadOnlyDictionary<long, double> queueFree) =>
        TtftGrowth(requests, queueFree) <= MaxTtftGrowth;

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

    private static double Wait(SimRequest r) => r.TokenTimesMs[0] - r.ArrivalMs;
}
