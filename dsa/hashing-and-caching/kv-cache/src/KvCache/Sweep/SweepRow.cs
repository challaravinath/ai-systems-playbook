namespace KvCache.Sweep;

/// <summary>The eviction policy on the GPU for one sweep case.</summary>
public enum Policy
{
    Lru,
    Arc,
    Belady,
}

public static class PolicyNames
{
    /// <summary>The name used in reports: LRU, ARC, Belady.</summary>
    public static string Label(this Policy policy) => policy switch
    {
        Policy.Lru => "LRU",
        Policy.Arc => "ARC",
        Policy.Belady => "Belady",
        _ => throw new ArgumentOutOfRangeException(nameof(policy), policy, "Unknown policy."),
    };
}

/// <summary>
/// One point of the sweep: the trace it ran on, GPU size in blocks, the GPU's eviction policy, the window of
/// requests in flight, and the CPU tier's size in blocks (null means no tiers: evicted blocks are gone).
/// </summary>
public sealed record SweepCase(string Trace, int GpuBlocks, Policy Policy, int Window, int? CpuBlocks)
{
    public override string ToString() =>
        $"{Trace}, {GpuBlocks} GPU blocks, {Policy.Label()}, window {Window}, " + (CpuBlocks is { } cpu ? $"CPU tier {cpu} blocks" : "no tiers");
}

/// <summary>
/// What one case did, all in blocks, all counts. Ceiling is the infinite-cache hit count over the requests that ran.
/// Every miss block was either loaded from a lower tier or computed again: GPU misses = LoadedFromCpu +
/// LoadedFromDisk + Recomputed. Without tiers the loads, moves and dropped copies are zero.
/// </summary>
public sealed record SweepRow(
    SweepCase Case,
    long Admitted,
    long Skipped,
    long EarlyReleases,
    long LookedUp,
    long Ceiling,
    long GpuHits,
    long LoadedFromCpu,
    long LoadedFromDisk,
    long Recomputed,
    long MovedToCpu,
    long MovedToDisk,
    long CopiesDropped,
    long Evictions,
    int PeakHeld);
