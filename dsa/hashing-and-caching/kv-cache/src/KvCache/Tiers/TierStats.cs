namespace KvCache.Tiers;

/// <summary>
/// Running totals for the tiers below the GPU, in blocks. The GPU keeps its own counts in CacheStats, where a
/// block loaded from a lower tier is still a miss (it wasn't on the GPU), so GPU misses = loaded + recomputed.
/// Every field is a count, so a replay gives the same numbers on any machine.
/// </summary>
public sealed record TierStats
{
    /// <summary>Miss blocks found in CPU memory and moved up to the GPU instead of being computed.</summary>
    public long LoadedFromCpu { get; init; }

    /// <summary>Miss blocks found on disk and moved up to the GPU instead of being computed.</summary>
    public long LoadedFromDisk { get; init; }

    /// <summary>Miss blocks whose KV was computed again: every miss block the lower-tier lookup didn't reach or didn't find.</summary>
    public long Recomputed { get; init; }

    /// <summary>Blocks evicted from the GPU and moved down to CPU memory.</summary>
    public long MovedToCpu { get; init; }

    /// <summary>Blocks pushed out of CPU memory onto disk, or sent straight there when the CPU tier's capacity is 0.</summary>
    public long MovedToDisk { get; init; }

    /// <summary>
    /// Blocks pushed out of CPU memory and forgotten, because the cache has no disk tier. With a CPU capacity of 0,
    /// every block evicted from the GPU except those in <see cref="CopiesDropped"/>. Always 0 with a disk tier.
    /// </summary>
    public long DroppedFromCpu { get; init; }

    /// <summary>
    /// Copies thrown away because the same key was just computed again on the GPU, and a key lives in one tier
    /// only. Either a lower-tier copy the lookup never reached (it had already stopped), or a copy the same
    /// admission evicted from the GPU before caching the key again.
    /// </summary>
    public long CopiesDropped { get; init; }
}
