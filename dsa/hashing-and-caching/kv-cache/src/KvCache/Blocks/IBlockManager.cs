namespace KvCache.Blocks;

/// <summary>
/// What a request got when it was admitted. Hit blocks were reused from the cache. Miss blocks had their KV
/// computed; they're cached, except when their key is already cached behind the first miss, in which case
/// they stay private to this request. Private blocks hold the rest (a partly filled last prompt block and any
/// output), which no other request can reuse.
/// </summary>
public readonly record struct Admission(int HitBlocks, int MissBlocks, int PrivateBlocks);

/// <summary>Running totals. Every field is a count, so a replay gives the same numbers on any machine.</summary>
public sealed record CacheStats
{
    public long Admitted { get; init; }
    public long Refused { get; init; }
    public long BlocksLookedUp { get; init; }
    public long HitBlocks { get; init; }
    public long MissBlocks { get; init; }
    public long PrivateBlocks { get; init; }
    public long Evictions { get; init; }
    public int PeakHeld { get; init; }
}

/// <summary>
/// The seam between the KV memory layer and whatever drives it: a trace replay, or the scheduler
/// through <see cref="IGrowableBlockManager"/>. A request names its full prompt blocks by key, in order (see <see cref="BlockHash"/>), plus a count
/// of tokens that need blocks of their own.
/// </summary>
public interface IBlockManager
{
    int Capacity { get; }

    int BlockSize { get; }

    CacheStats Stats { get; }

    /// <summary>
    /// Admits a request: reuses the longest cached prefix of its keys, then computes and caches the rest, then
    /// adds private blocks for <paramref name="privateTokens"/>. All or nothing: if the blocks can't be found,
    /// nothing changes, no policy hears of it, and the result is null.
    /// </summary>
    Admission? TryAdmit(long request, IReadOnlyList<ulong> fullBlockKeys, int privateTokens);

    /// <summary>Ends a request. Its cached blocks stay for later hits until evicted; private blocks are emptied.</summary>
    void Release(long request);
}
