namespace KvCache.Blocks;

/// <summary>
/// What a lookup found for a prompt. <see cref="OnGpu"/> leading blocks are cached on the GPU and would be hits.
/// <see cref="Loadable"/> blocks after them sit in a lower tier and can be loaded instead of computed, if the
/// request takes a block for each of them when it starts.
/// </summary>
public readonly record struct PrefixLookup(int OnGpu, int Loadable);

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
/// <para>
/// A scheduler looks a prompt up before starting it, as vLLM asks its GPU cache and then its CPU or disk
/// connector before handing out blocks. Loading happens only at the start; a key reached later by a grow is
/// computed.
/// </para>
/// </summary>
public interface IGrowableBlockManager : IBlockManager
{
    /// <summary>Empty blocks plus kept blocks that could be evicted. The most a running request can grow by now.</summary>
    int AvailableBlocks { get; }

    /// <summary>Looks a prompt up and changes nothing. No counts, no policy calls, no tier moves.</summary>
    PrefixLookup Lookup(IReadOnlyList<ulong> promptKeys);

    /// <summary>
    /// Starts a request. Reuses the longest cached prefix of <paramref name="promptKeys"/>, then takes
    /// <paramref name="firstBlocks"/> new blocks. All or nothing as in <see cref="IBlockManager.TryAdmit"/>,
    /// and a refusal counts in <see cref="CacheStats.Refused"/>. The key list is copied.
    /// To load every block a lower tier holds, pass at least <see cref="PrefixLookup.Loadable"/> from
    /// <see cref="Lookup"/>. Loadable blocks left out now are computed later, when a grow reaches them.
    /// </summary>
    Admission? TryStart(long request, IReadOnlyList<ulong> promptKeys, int firstBlocks);

    /// <summary>
    /// Gives a running request <paramref name="blocks"/> more blocks. Empty blocks go first, then kept blocks are
    /// evicted; a block in use is never taken. False if there aren't enough, and then nothing changes and no policy
    /// hears of it. A false here isn't counted as a refusal, since the request is still running.
    /// </summary>
    bool TryGrow(long request, int blocks);

    /// <summary>
    /// Ends a request that stops before it finishes, when it is pre-empted or cancelled. Its first
    /// <paramref name="keepBlocks"/> blocks, in order, were fully computed (or reused, or loaded) and are released
    /// as <see cref="IBlockManager.Release"/> does. Any later block was not fully computed. vLLM caches a block
    /// only once it is full, so here such a block loses its key and is emptied, and the policy is told it is
    /// forgotten (never that it is kept).
    /// Keeping every block is a plain release. Throws, changing nothing, if <paramref name="keepBlocks"/> is
    /// below the reused prefix or above the blocks held, or if a block to forget is held by another request too.
    /// </summary>
    void Release(long request, int keepBlocks);
}
