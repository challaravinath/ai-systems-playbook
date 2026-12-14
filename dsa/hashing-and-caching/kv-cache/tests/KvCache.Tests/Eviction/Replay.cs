using KvCache.Blocks;
using KvCache.Eviction;

namespace KvCache.Tests.Eviction;

/// <summary>
/// Runs a small workload through a PrefixCache under one policy. Requests are admitted in order with up to
/// `window` in flight: request i is released just before request i + window is admitted, and the rest at the end.
/// </summary>
internal static class Replay
{
    public sealed record Request(ulong[] Keys, int PrivateTokens);

    /// <summary>
    /// Hit blocks for the workload under one policy. Throws if a request is refused. Whether a request fits can
    /// depend on earlier evictions (a cached key behind a miss makes a private copy), so the test workloads leave
    /// room to spare.
    /// </summary>
    public static long Hits(int capacity, int blockSize, IReadOnlyList<Request> workload, IEvictionPolicy policy, int window = 1)
    {
        var cache = new PrefixCache(capacity, blockSize, policy);
        for (int i = 0; i < workload.Count; i++)
        {
            if (i >= window)
                cache.Release(i - window);
            if (cache.TryAdmit(i, workload[i].Keys, workload[i].PrivateTokens) is null)
                throw new InvalidOperationException($"Request {i} was refused; the workload must leave more room.");
        }
        for (int i = Math.Max(0, workload.Count - window); i < workload.Count; i++)
            cache.Release(i);
        return cache.Stats.HitBlocks;
    }
}
