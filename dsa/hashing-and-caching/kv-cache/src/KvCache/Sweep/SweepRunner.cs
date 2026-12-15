using KvCache.Blocks;
using KvCache.Eviction;
using KvCache.Tiers;
using KvCache.Traces;

namespace KvCache.Sweep;

/// <summary>
/// Runs one sweep case: builds the policy and the block manager, replays the requests with <see cref="TraceReplay"/>,
/// and returns every count as one row.
/// <list type="bullet">
/// <item>ARC gets the GPU size as its capacity.</item>
/// <item>Belady gets the full-block keys of the requests that run (<see cref="TraceReplay.Fitting(IEnumerable{TraceRequest}, int, int)"/>).
/// That is exactly the stream the replay feeds it: Fitting skips by the same rule as the replay, every other request
/// is admitted (the replay throws on a refusal), and each admission reports all its full-block keys in order. So the
/// stream is always used up exactly.</item>
/// <item>Belady with tiers is refused (TieredCache throws): it is the yardstick for the GPU alone, and with a
/// second chance below, the best GPU eviction depends on that tier.</item>
/// </list>
/// The ceiling is computed over the same requests that run.
/// </summary>
public static class SweepRunner
{
    public static SweepRow Run(IReadOnlyList<TraceRequest> requests, int blockSize, SweepCase sweepCase)
    {
        ArgumentNullException.ThrowIfNull(requests);
        ArgumentNullException.ThrowIfNull(sweepCase);

        var fitting = TraceReplay.Fitting(requests, sweepCase.GpuBlocks, blockSize);
        IEvictionPolicy policy = sweepCase.Policy switch
        {
            Policy.Lru => new LruPolicy(),
            Policy.Arc => new ArcPolicy(sweepCase.GpuBlocks),
            Policy.Belady => new BeladyPolicy(fitting.SelectMany(r => r.FullBlockKeys).ToList()),
            _ => throw new ArgumentOutOfRangeException(nameof(sweepCase), $"Unknown policy {sweepCase.Policy}."),
        };

        IBlockManager manager = sweepCase.CpuBlocks is { } cpu
            ? new TieredCache(sweepCase.GpuBlocks, blockSize, policy, cpu)
            : new PrefixCache(sweepCase.GpuBlocks, blockSize, policy);

        var counts = TraceReplay.Run(manager, requests, sweepCase.Window);

        var gpu = manager.Stats;
        var tiers = (manager as TieredCache)?.Tiers ?? new TierStats { Recomputed = gpu.MissBlocks };
        return new SweepRow(
            sweepCase,
            counts.Admitted,
            counts.Skipped,
            counts.EarlyReleases,
            gpu.BlocksLookedUp,
            PrefixBound.Hits(fitting),
            gpu.HitBlocks,
            tiers.LoadedFromCpu,
            tiers.LoadedFromDisk,
            tiers.Recomputed,
            tiers.MovedToCpu,
            tiers.MovedToDisk,
            tiers.CopiesDropped,
            gpu.Evictions,
            gpu.PeakHeld);
    }
}
