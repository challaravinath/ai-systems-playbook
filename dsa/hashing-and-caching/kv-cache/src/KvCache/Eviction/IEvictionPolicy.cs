namespace KvCache.Eviction;

/// <summary>
/// Chooses which kept block to give up when the pool has no empty block left. Only kept blocks (cached, no
/// holders) can be evicted; blocks in use are never offered.
/// The prefix cache keeps this contract, so every policy sees the same stream:
/// <list type="bullet">
/// <item>OnAccess fires for every full block of every request, in request order, hit or miss. It does not stop
/// at the first miss, so an offline policy can line its precomputed stream up with the calls one to one.</item>
/// <item>For a hit on a kept block, OnAccess comes before OnReused.</item>
/// <item>OnKept is called only for keys that OnAccess has already reported.</item>
/// <item>OnForgotten is called only for a key whose block is in use and was never kept.</item>
/// <item>TryEvict is called only when the pool has no empty block.</item>
/// <item>Under <see cref="KvCache.Blocks.IGrowableBlockManager"/> a key is reported when its block is taken, so the
/// keys of requests that grow side by side interleave, and keys a request never took a block for are never
/// reported.</item>
/// </list>
/// </summary>
public interface IEvictionPolicy
{
    /// <summary>Kept blocks the policy can evict right now.</summary>
    int Count { get; }

    /// <summary>
    /// A request's full block with this key, in request order. Hit means it was served from the cache (in use
    /// or kept) as part of the request's matched prefix; every block after the first miss reports a miss.
    /// Policies that learn from the access stream (ARC, Belady) use this; LRU doesn't need it.
    /// </summary>
    void OnAccess(ulong key, bool hit);

    /// <summary>A cached block lost its last holder and can now be evicted.</summary>
    void OnKept(int block, ulong key);

    /// <summary>A kept block was hit and is in use again, so it can't be evicted.</summary>
    void OnReused(int block);

    /// <summary>Picks a kept block to evict and stops tracking it. False if nothing can be evicted.</summary>
    bool TryEvict(out int block, out ulong key);

    /// <summary>
    /// A block taken for this key was never fully computed and is emptied while still in use, as when a request
    /// is pre-empted or cancelled partway through a block. The key is no longer cached.
    /// It was reported by OnAccess and never kept. Policies that track cached keys, not just kept blocks (ARC),
    /// forget it; the rest have nothing to do.
    /// </summary>
    void OnForgotten(ulong key) { }
}
