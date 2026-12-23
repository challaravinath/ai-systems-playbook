using KvCache.Eviction;

namespace KvCache.Blocks;

/// <summary>
/// A prefix cache over one block pool. A map from block key to block finds the longest cached prefix of a
/// request; reference counts let many requests share those blocks; a block whose last holder leaves is kept
/// for later hits and handed to the eviction policy, which gives one up only when no empty block is left.
/// <para>
/// Rules, each one tested:
/// <list type="bullet">
/// <item>A lookup stops at the first missing key, as in vLLM. A later key may still be cached (its parent was
/// evicted); that copy can't be used now and is left where it is, and this request's block for that key stays
/// private, even if this request's own eviction then takes the old copy. The cached copy becomes reachable again
/// once its parent is cached. vLLM differs here. Its block pool notes "We currently don't de-duplicate the blocks
/// in the cache", so its second copy is cached too and stays after release. In the Part A sweep this case came up
/// for 9,516 of 79.5 million blocks looked up, about 0.012%.</item>
/// <item>Empty blocks are used before any kept block is evicted. vLLM keeps empty and cached blocks in one free
/// queue, so it can evict a cached block while an empty one waits; this class doesn't.</item>
/// <item>On release, blocks are handed to the policy last block first, as vLLM frees them, so under LRU a
/// request's deepest block goes first and its first block last.</item>
/// <item>A request can also start with only part of its blocks and grow later (<see cref="IGrowableBlockManager"/>).
/// <see cref="TryAdmit"/> is a start that takes every block at once.</item>
/// <item>A request that stops early can be released with the count of its blocks fully computed. Its later
/// cached blocks lose their keys and are emptied, since vLLM caches only full blocks. The policy hears of each
/// through OnForgotten.</item>
/// </list>
/// </para>
/// </summary>
public sealed class PrefixCache : IGrowableBlockManager
{
    private readonly BlockPool _pool;
    private readonly IEvictionPolicy _policy;
    private readonly Dictionary<ulong, int> _blockOf = [];
    private readonly Dictionary<int, ulong> _keyOf = [];
    private readonly Dictionary<long, Holding> _requests = [];
    private CacheStats _stats = new();

    public PrefixCache(int capacity, int blockSize, IEvictionPolicy policy)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(blockSize);
        ArgumentNullException.ThrowIfNull(policy);
        _pool = new BlockPool(capacity);
        _policy = policy;
        BlockSize = blockSize;
    }

    public int Capacity => _pool.Capacity;

    public int BlockSize { get; }

    public CacheStats Stats => _stats;

    /// <summary>Blocks by state; they always add up to Capacity.</summary>
    public (int Empty, int Held, int Kept) Blocks => (_pool.EmptyCount, _pool.HeldCount, _pool.KeptCount);

    /// <summary>Blocks the cache can find by key right now, held or kept.</summary>
    public int CachedBlocks => _blockOf.Count;

    public bool Contains(ulong key) => _blockOf.ContainsKey(key);

    /// <inheritdoc cref="IGrowableBlockManager.AvailableBlocks"/>
    public int AvailableBlocks => _pool.EmptyCount + _policy.Count;

    /// <inheritdoc/>
    /// <remarks>With no tier below, nothing is loadable.</remarks>
    public PrefixLookup Lookup(IReadOnlyList<ulong> promptKeys)
    {
        ArgumentNullException.ThrowIfNull(promptKeys);
        int hits = 0;
        while (hits < promptKeys.Count && _blockOf.ContainsKey(promptKeys[hits]))
            hits++;
        return new PrefixLookup(hits, 0);
    }

    public Admission? TryAdmit(long request, IReadOnlyList<ulong> fullBlockKeys, int privateTokens)
    {
        ArgumentNullException.ThrowIfNull(fullBlockKeys);
        ArgumentOutOfRangeException.ThrowIfNegative(privateTokens);
        long privateBlocks = ((long)privateTokens + BlockSize - 1) / BlockSize;
        // Every block at once, the misses and then the private blocks.
        return Start(request, fullBlockKeys, hits => fullBlockKeys.Count - hits + privateBlocks);
    }

    public Admission? TryStart(long request, IReadOnlyList<ulong> promptKeys, int firstBlocks)
    {
        ArgumentNullException.ThrowIfNull(promptKeys);
        ArgumentOutOfRangeException.ThrowIfNegative(firstBlocks);
        return Start(request, promptKeys, _ => firstBlocks);
    }

    public bool TryGrow(long request, int blocks)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(blocks);
        if (!_requests.TryGetValue(request, out var holding))
            throw new KeyNotFoundException($"Request {request} isn't admitted.");
        // The request's own blocks are held, so none of them is among the evictable ones.
        if (blocks > AvailableBlocks)
            return false;

        var (misses, privateBlocks, evictions) = TakeNext(holding, blocks);
        _stats = _stats with
        {
            MissBlocks = _stats.MissBlocks + misses,
            PrivateBlocks = _stats.PrivateBlocks + privateBlocks,
            Evictions = _stats.Evictions + evictions,
            PeakHeld = Math.Max(_stats.PeakHeld, _pool.HeldCount),
        };
        return true;
    }

    private Admission? Start(long request, IReadOnlyList<ulong> fullBlockKeys, Func<int, long> newBlocksFor)
    {
        if (_requests.ContainsKey(request))
            throw new InvalidOperationException($"Request {request} is already admitted.");

        // Plan first, change nothing: how long is the cached prefix, and can the new blocks be found?
        // A kept block reused here stops being evictable. Count each such block once, even if its key repeats
        // (with chained keys only a hash collision can repeat one).
        int hits = 0;
        var keptHits = new HashSet<int>();
        while (hits < fullBlockKeys.Count && _blockOf.TryGetValue(fullBlockKeys[hits], out int cached))
        {
            if (_pool.RefCount(cached) == 0)
                keptHits.Add(cached);
            hits++;
        }

        long needed = newBlocksFor(hits);
        long available = _pool.EmptyCount + (_policy.Count - keptHits.Count);
        if (needed > available)
        {
            _stats = _stats with { Refused = _stats.Refused + 1 };
            return null;
        }

        // Commit. Hits are taken first, so the evictions below can never take a block this request reuses.
        var holding = new Holding(fullBlockKeys.Skip(hits)) { Hits = hits };
        for (int i = 0; i < hits; i++)
        {
            ulong key = fullBlockKeys[i];
            int block = _blockOf[key];
            _policy.OnAccess(key, hit: true);
            bool wasKept = _pool.RefCount(block) == 0;
            _pool.Retain(block);
            if (wasKept)
                _policy.OnReused(block);
            holding.Cached.Add(block);
            holding.InOrder.Add(block);
        }

        var (misses, privateBlocks, evictions) = TakeNext(holding, (int)needed);
        _requests.Add(request, holding);
        _stats = _stats with
        {
            Admitted = _stats.Admitted + 1,
            BlocksLookedUp = _stats.BlocksLookedUp + fullBlockKeys.Count,
            HitBlocks = _stats.HitBlocks + hits,
            MissBlocks = _stats.MissBlocks + misses,
            PrivateBlocks = _stats.PrivateBlocks + privateBlocks,
            Evictions = _stats.Evictions + evictions,
            PeakHeld = Math.Max(_stats.PeakHeld, _pool.HeldCount),
        };
        return new Admission(hits, misses, privateBlocks);
    }

    /// <summary>Takes the request's next blocks, one per remaining prompt key in order, then private ones.</summary>
    private (int Misses, int Private, int Evictions) TakeNext(Holding holding, int count)
    {
        int misses = 0, privateBlocks = 0, evictions = 0;
        for (int i = 0; i < count; i++)
        {
            if (!holding.KeysLeft.TryDequeue(out ulong key))
            {
                int own = TakeBlock(ref evictions);
                holding.Private.Add(own);
                holding.InOrder.Add(own);
                privateBlocks++;
                continue;
            }

            // Decided before taking the block: the eviction below may take the old copy of this very key.
            bool cachedAlready = _blockOf.ContainsKey(key);
            _policy.OnAccess(key, hit: false);
            int block = TakeBlock(ref evictions);
            if (!cachedAlready)
            {
                _blockOf.Add(key, block);
                _keyOf.Add(block, key);
                holding.Cached.Add(block);
            }
            else
            {
                holding.Private.Add(block);
            }
            holding.InOrder.Add(block);
            misses++;
        }
        return (misses, privateBlocks, evictions);
    }

    public void Release(long request)
    {
        if (!_requests.Remove(request, out var holding))
            throw new KeyNotFoundException($"Request {request} isn't admitted.");
        ReleaseBlocks(holding);
    }

    /// <inheritdoc/>
    public void Release(long request, int keepBlocks)
    {
        if (!_requests.TryGetValue(request, out var holding))
            throw new KeyNotFoundException($"Request {request} isn't admitted.");
        if (keepBlocks < holding.Hits || keepBlocks > holding.InOrder.Count)
            throw new ArgumentOutOfRangeException(nameof(keepBlocks), keepBlocks,
                $"Request {request} reused {holding.Hits} blocks and holds {holding.InOrder.Count}.");

        // Private blocks have no key, so these are the request's own cached blocks past the count.
        var forget = holding.InOrder.Skip(keepBlocks).Where(_keyOf.ContainsKey).ToList();
        if (forget.Any(block => _pool.RefCount(block) > 1))
            throw new InvalidOperationException(
                $"Request {request} shares a block past {keepBlocks}. Another request reused it, so it can't be forgotten.");

        _requests.Remove(request);
        foreach (int block in forget)
        {
            ulong key = _keyOf[block];
            _blockOf.Remove(key);
            _keyOf.Remove(block);
            _policy.OnForgotten(key);
            holding.Cached.Remove(block);
            holding.Private.Add(block);
        }
        ReleaseBlocks(holding);
    }

    private void ReleaseBlocks(Holding holding)
    {
        foreach (int block in holding.Private)
        {
            _pool.Release(block);
            _pool.Return(block);
        }

        for (int i = holding.Cached.Count - 1; i >= 0; i--)
        {
            int block = holding.Cached[i];
            if (_pool.Release(block) == 0)
                _policy.OnKept(block, _keyOf[block]);
        }
    }

    private int TakeBlock(ref int evictions)
    {
        if (_pool.TryTake(out int block))
            return block;

        if (!_policy.TryEvict(out int victim, out ulong key))
            throw new InvalidOperationException("The admission plan promised a block the policy couldn't evict.");

        _blockOf.Remove(key);
        _keyOf.Remove(victim);
        _pool.Return(victim);
        evictions++;
        _pool.TryTake(out block);
        return block;
    }

    private sealed class Holding(IEnumerable<ulong> keysLeft)
    {
        public List<int> Cached { get; } = [];
        public List<int> Private { get; } = [];

        /// <summary>Every block the request holds, in prompt order: its cached prefix, then each block taken.</summary>
        public List<int> InOrder { get; } = [];

        public int Hits { get; init; }

        /// <summary>Prompt keys after the cached prefix that have no block yet.</summary>
        public Queue<ulong> KeysLeft { get; } = new(keysLeft);
    }
}
