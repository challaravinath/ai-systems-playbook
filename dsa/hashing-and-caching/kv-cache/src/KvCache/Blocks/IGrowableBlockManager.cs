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
    /// <para>
    /// At most <paramref name="maxReused"/> leading blocks are reused, counting GPU hits and loads together.
    /// vLLM caches a block once all its tokens are scheduled, so a scheduler passes the index of the first block
    /// another request has scheduled only part of. The keys after the limit are taken as new blocks and computed.
    /// A key already on the GPU gets a private copy, and a lower-tier copy is dropped. A lookup of the first <paramref name="maxReused"/> keys finds
    /// what such a start reuses.
    /// </para>
    /// </summary>
    Admission? TryStart(long request, IReadOnlyList<ulong> promptKeys, int firstBlocks, int maxReused = int.MaxValue);

    /// <summary>
    /// Gives a running request <paramref name="blocks"/> more blocks. Empty blocks go first, then kept blocks are
    /// evicted; a block in use is never taken. False if there aren't enough, and then nothing changes and no policy
    /// hears of it. A false here isn't counted as a refusal, since the request is still running.
    /// </summary>
    bool TryGrow(long request, int blocks);
}
