namespace KvCache.Blocks;

/// <summary>
/// The prefix cache with vLLM's free-block order: one queue holds every block with no holders, empty or
/// cached, and a new block always comes from the head. vLLM's design doc: "When the head block (least
/// recently used block) of the free queue is cached, we have to evict the block", and freed blocks go to the
/// tail "in the *reverse* order". So a cached block at the head is evicted even if an empty block waits
/// further back, which <see cref="PrefixCache"/> never does.
/// Everything else matches PrefixCache: the lookup stops at the first miss, only full blocks are cached,
/// admission is all or nothing, and a key cached behind the first miss is left alone. This class exists so
/// the difference between the two free orders can be measured instead of assumed.
/// </summary>
public sealed class SingleQueueCache : IBlockManager
{
    private readonly int[] _refCounts;
    private readonly ulong?[] _keyOfBlock;
    private readonly LinkedListNode<int>?[] _queueNode;
    private readonly LinkedList<int> _freeQueue = new();
    private readonly Dictionary<ulong, int> _blockOf = [];
    private readonly Dictionary<long, List<int>> _requests = [];
    private CacheStats _stats = new();
    private int _held;

    public SingleQueueCache(int capacity, int blockSize)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(capacity);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(blockSize);
        BlockSize = blockSize;
        _refCounts = new int[capacity];
        _keyOfBlock = new ulong?[capacity];
        _queueNode = new LinkedListNode<int>?[capacity];
        for (int block = 0; block < capacity; block++)
            _queueNode[block] = _freeQueue.AddLast(block);
    }

    public int Capacity => _refCounts.Length;

    public int BlockSize { get; }

    public CacheStats Stats => _stats;

    /// <summary>Blocks by state, the same three as <see cref="BlockPool"/>: empty, held, kept.</summary>
    public (int Empty, int Held, int Kept) Blocks
    {
        get
        {
            int kept = _blockOf.Values.Count(b => _refCounts[b] == 0);
            return (Capacity - _held - kept, _held, kept);
        }
    }

    public int CachedBlocks => _blockOf.Count;

    /// <summary>The free queue, head first. For tests.</summary>
    internal IEnumerable<int> FreeOrder => _freeQueue;

    public bool Contains(ulong key) => _blockOf.ContainsKey(key);

    public Admission? TryAdmit(long request, IReadOnlyList<ulong> fullBlockKeys, int privateTokens)
    {
        ArgumentNullException.ThrowIfNull(fullBlockKeys);
        ArgumentOutOfRangeException.ThrowIfNegative(privateTokens);
        if (_requests.ContainsKey(request))
            throw new InvalidOperationException($"Request {request} is already admitted.");

        int hits = 0;
        var keptHits = new HashSet<int>();
        while (hits < fullBlockKeys.Count && _blockOf.TryGetValue(fullBlockKeys[hits], out int cached))
        {
            if (_refCounts[cached] == 0)
                keptHits.Add(cached);
            hits++;
        }

        int misses = fullBlockKeys.Count - hits;
        int privateBlocks = (int)(((long)privateTokens + BlockSize - 1) / BlockSize);
        if ((long)misses + privateBlocks > _freeQueue.Count - keptHits.Count)
        {
            _stats = _stats with { Refused = _stats.Refused + 1 };
            return null;
        }

        var mine = new List<int>(fullBlockKeys.Count + privateBlocks);
        for (int i = 0; i < hits; i++)
        {
            int block = _blockOf[fullBlockKeys[i]];
            if (_refCounts[block] == 0)
            {
                _freeQueue.Remove(_queueNode[block]!);
                _queueNode[block] = null;
                _held++;
            }
            _refCounts[block]++;
            mine.Add(block);
        }

        int evictions = 0;
        for (int i = hits; i < fullBlockKeys.Count; i++)
        {
            // Decided before taking the block, as in PrefixCache: the head may be the old copy of this very key.
            bool cachedAlready = _blockOf.ContainsKey(fullBlockKeys[i]);
            int block = TakeHead(ref evictions);
            if (!cachedAlready)
            {
                _blockOf.Add(fullBlockKeys[i], block);
                _keyOfBlock[block] = fullBlockKeys[i];
            }
            mine.Add(block);
        }

        for (int i = 0; i < privateBlocks; i++)
            mine.Add(TakeHead(ref evictions));

        _requests.Add(request, mine);
        _stats = _stats with
        {
            Admitted = _stats.Admitted + 1,
            BlocksLookedUp = _stats.BlocksLookedUp + fullBlockKeys.Count,
            HitBlocks = _stats.HitBlocks + hits,
            MissBlocks = _stats.MissBlocks + misses,
            PrivateBlocks = _stats.PrivateBlocks + privateBlocks,
            Evictions = _stats.Evictions + evictions,
            PeakHeld = Math.Max(_stats.PeakHeld, _held),
        };
        return new Admission(hits, misses, privateBlocks);
    }

    /// <summary>Every block of the request whose last holder leaves goes to the tail, last block first.</summary>
    public void Release(long request)
    {
        if (!_requests.Remove(request, out var mine))
            throw new KeyNotFoundException($"Request {request} isn't admitted.");

        for (int i = mine.Count - 1; i >= 0; i--)
        {
            int block = mine[i];
            if (--_refCounts[block] == 0)
            {
                _held--;
                _queueNode[block] = _freeQueue.AddLast(block);
            }
        }
    }

    private int TakeHead(ref int evictions)
    {
        int block = _freeQueue.First!.Value;
        _freeQueue.RemoveFirst();
        _queueNode[block] = null;
        if (_keyOfBlock[block] is { } key)
        {
            _blockOf.Remove(key);
            _keyOfBlock[block] = null;
            evictions++;
        }
        _refCounts[block] = 1;
        _held++;
        return block;
    }
}
