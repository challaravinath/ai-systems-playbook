namespace KvCache.Blocks;

/// <summary>
/// A block manager a scheduler can drive step by step. vLLM looks up a request's cached prefix once, when the
/// request starts, and then gives it blocks only for the tokens computed in each step. A long prompt read in
/// chunks fills memory chunk by chunk, and an answer takes a new block each time its last one is full.
/// <para>
/// New blocks follow the request's prompt keys in order and are named and cached as in
/// <see cref="IBlockManager.TryAdmit"/>. Once the prompt keys run out, new blocks are private.
/// Each key is reported to the eviction policy when its block is taken, so requests that grow side by side
/// interleave their keys. Offline policies that expect each request's keys together (Belady) don't fit here.
/// </para>
/// </summary>
public interface IGrowableBlockManager : IBlockManager
{
    /// <summary>Empty blocks plus kept blocks that could be evicted. The most a running request can grow by now.</summary>
    int AvailableBlocks { get; }

    /// <summary>
    /// Starts a request. Reuses the longest cached prefix of <paramref name="promptKeys"/>, then takes
    /// <paramref name="firstBlocks"/> new blocks. All or nothing as in <see cref="IBlockManager.TryAdmit"/>,
    /// and a refusal counts in <see cref="CacheStats.Refused"/>. The key list is copied.
    /// </summary>
    Admission? TryStart(long request, IReadOnlyList<ulong> promptKeys, int firstBlocks);

    /// <summary>
    /// Gives a running request <paramref name="blocks"/> more blocks. Empty blocks go first, then kept blocks are
    /// evicted; a block in use is never taken. False if there aren't enough, and then nothing changes and no policy
    /// hears of it. A false here isn't counted as a refusal, since the request is still running.
    /// </summary>
    bool TryGrow(long request, int blocks);
}
