using KvCache.Traces;

namespace KvCache.Sweep;

/// <summary>
/// The sweep's cases for one trace. GPU sizes are shares of the trace's unique full blocks (1, 2, 5, 10 and 25% by
/// default), plus "room for all": every request's blocks with no sharing, where nothing is ever evicted and every
/// policy must reach the ceiling. That last size is a control for the harness, not a realistic GPU.
/// <para>
/// For each GPU size and window: LRU, ARC and Belady on the GPU alone, then LRU and ARC with a CPU tier of
/// <see cref="CpuMultiple"/> times the GPU (a disk tier below holds the rest). Belady has no tiered case: it is the
/// yardstick for the GPU alone, and with a second chance below, the best GPU eviction depends on that tier.
/// </para>
/// </summary>
public static class SweepGrid
{
    public static readonly IReadOnlyList<double> DefaultShares = [0.01, 0.02, 0.05, 0.10, 0.25];
    public static readonly IReadOnlyList<int> DefaultWindows = [1, 8, 32, 128];
    public const int CpuMultiple = 4;

    public static int UniqueBlocks(IEnumerable<TraceRequest> requests)
    {
        ArgumentNullException.ThrowIfNull(requests);
        return requests.SelectMany(r => r.FullBlockKeys).Distinct().Count();
    }

    /// <summary>GPU blocks that hold every request at once with no sharing: nothing is ever evicted.</summary>
    public static int RoomForAll(IEnumerable<TraceRequest> requests, int blockSize)
    {
        ArgumentNullException.ThrowIfNull(requests);
        return checked(requests.Sum(r => TraceReplay.BlocksNeeded(r, blockSize)));
    }

    /// <summary>The GPU sizes in blocks, smallest first, each at least 1 and none twice.</summary>
    public static IReadOnlyList<int> GpuSizes(IReadOnlyList<TraceRequest> requests, int blockSize, IReadOnlyList<double>? shares = null)
    {
        ArgumentNullException.ThrowIfNull(requests);
        shares ??= DefaultShares;
        foreach (double share in shares)
            if (share is not (> 0 and <= 1))
                throw new ArgumentOutOfRangeException(nameof(shares), share, "A share must be above 0 and at most 1.");

        int roomForAll = RoomForAll(requests, blockSize);
        if (roomForAll == 0)
            throw new ArgumentException("The trace has no blocks to cache.", nameof(requests));
        int unique = UniqueBlocks(requests);
        return shares.Select(s => Math.Max(1, (int)Math.Round(s * unique, MidpointRounding.AwayFromZero)))
            .Append(roomForAll)
            .Distinct()
            .Order()
            .ToList();
    }

    public static IReadOnlyList<SweepCase> Cases(string trace, IReadOnlyList<TraceRequest> requests, int blockSize,
        IReadOnlyList<double>? shares = null, IReadOnlyList<int>? windows = null)
    {
        ArgumentNullException.ThrowIfNull(trace);
        if (trace.Length == 0 || trace.IndexOfAny([',', '"', '\r', '\n']) >= 0)
            throw new ArgumentException("A trace name must be non-empty, with no comma, quote or line break: it goes into CSV and markdown as is.", nameof(trace));
        windows ??= DefaultWindows;
        foreach (int window in windows)
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(window, nameof(windows));

        var cases = new List<SweepCase>();
        foreach (int gpu in GpuSizes(requests, blockSize, shares))
        foreach (int window in windows.Distinct())
        {
            foreach (var policy in new[] { Policy.Lru, Policy.Arc, Policy.Belady })
                cases.Add(new SweepCase(trace, gpu, policy, window, null));
            foreach (var policy in new[] { Policy.Lru, Policy.Arc })
                cases.Add(new SweepCase(trace, gpu, policy, window, checked(CpuMultiple * gpu)));
        }
        return cases;
    }
}
