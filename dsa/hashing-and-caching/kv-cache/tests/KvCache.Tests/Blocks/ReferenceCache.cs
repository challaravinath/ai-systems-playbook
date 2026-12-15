namespace KvCache.Tests.Blocks;

/// <summary>
/// The answer key for PrefixCache under LRU: the same rules written as plainly as possible, with lists and
/// linear scans, no block ids and no shared code. Slow, but each rule is one obvious line.
/// It counts block slots instead of tracking blocks: a cached entry is one slot, a private block is one slot.
/// </summary>
internal sealed class ReferenceCache(int capacity, int blockSize)
{
    private sealed class Entry
    {
        public required ulong Key;
        public int Holders;
        public long KeptAt;
    }

    private readonly List<Entry> _cached = [];
    private readonly Dictionary<long, (List<Entry> Cached, int Private)> _requests = [];
    private long _clock;
    private int _privateSlots;

    public long Evictions { get; private set; }

    /// <summary>Every evicted key, oldest eviction first.</summary>
    public List<ulong> EvictedKeys { get; } = [];

    public int Kept => _cached.Count(e => e.Holders == 0);

    public int Used => _cached.Count + _privateSlots;

    public (int Hits, int Misses, int Private)? TryAdmit(long request, IReadOnlyList<ulong> keys, int privateTokens)
    {
        int hits = 0;
        while (hits < keys.Count && _cached.Any(e => e.Key == keys[hits]))
            hits++;

        int privateBlocks = (privateTokens + blockSize - 1) / blockSize;
        int keptHits = keys.Take(hits).Distinct().Count(k => _cached.Single(e => e.Key == k).Holders == 0);
        int free = capacity - Used + (Kept - keptHits);
        if (keys.Count - hits + privateBlocks > free)
            return null;

        var mine = new List<Entry>();
        foreach (ulong key in keys.Take(hits))
        {
            var entry = _cached.Single(e => e.Key == key);
            entry.Holders++;
            mine.Add(entry);
        }

        int extraPrivate = 0;
        foreach (ulong key in keys.Skip(hits))
        {
            var existing = _cached.SingleOrDefault(e => e.Key == key);
            MakeRoom();
            if (existing is not null)
            {
                extraPrivate++;
                _privateSlots++;
                continue;
            }
            var entry = new Entry { Key = key, Holders = 1 };
            _cached.Add(entry);
            mine.Add(entry);
        }

        for (int i = 0; i < privateBlocks; i++)
        {
            MakeRoom();
            _privateSlots++;
        }

        _requests.Add(request, (mine, privateBlocks + extraPrivate));
        return (hits, keys.Count - hits, privateBlocks);
    }

    public void Release(long request)
    {
        var (mine, privateCount) = _requests[request];
        _requests.Remove(request);
        _privateSlots -= privateCount;
        for (int i = mine.Count - 1; i >= 0; i--)
        {
            mine[i].Holders--;
            if (mine[i].Holders == 0)
                mine[i].KeptAt = ++_clock;
        }
    }

    public bool Contains(ulong key) => _cached.Any(e => e.Key == key);

    public int CachedCount => _cached.Count;

    private void MakeRoom()
    {
        if (Used < capacity)
            return;

        var oldest = _cached.Where(e => e.Holders == 0).MinBy(e => e.KeptAt)
            ?? throw new InvalidOperationException("no room");
        _cached.Remove(oldest);
        EvictedKeys.Add(oldest.Key);
        Evictions++;
    }
}
