namespace KvCache.Tests.Blocks;

/// <summary>
/// The answer key for PrefixCache under LRU: the same rules written as plainly as possible, with lists and
/// linear scans, no block ids and no shared code. Slow, but each rule is one obvious line.
/// It counts block slots instead of tracking blocks: a cached entry is one slot, a private block is one slot.
/// TryStart and TryGrow are the step-by-step path. A start takes the cached prefix and some new blocks, a grow
/// takes more, each new block going to the next prompt key and then to private use. Their totals are kept for
/// the tests to compare. Release with a block count ends a started request early: its blocks past that count
/// were never fully computed, so their keys are forgotten.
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
    private sealed class Running
    {
        public List<Entry> Cached = [];
        public int Private;
        public List<ulong> KeysLeft = [];

        /// <summary>Every block in order on the step-by-step path: its entry if cached here, null if private.</summary>
        public List<Entry?> InOrder = [];
        public int Hits;
    }

    private readonly Dictionary<long, Running> _requests = [];
    private long _clock;
    private int _privateSlots;

    public long Evictions { get; private set; }

    /// <summary>Totals on the step-by-step path only.</summary>
    public long StartedMisses { get; private set; }
    public long StartedPrivate { get; private set; }
    public int PeakHeld { get; private set; }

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

        _requests.Add(request, new Running { Cached = mine, Private = privateBlocks + extraPrivate });
        return (hits, keys.Count - hits, privateBlocks);
    }

    public (int Hits, int Misses, int Private)? TryStart(long request, IReadOnlyList<ulong> keys, int firstBlocks)
    {
        int hits = 0;
        while (hits < keys.Count && _cached.Any(e => e.Key == keys[hits]))
            hits++;

        int keptHits = keys.Take(hits).Distinct().Count(k => _cached.Single(e => e.Key == k).Holders == 0);
        int free = capacity - Used + (Kept - keptHits);
        if (firstBlocks > free)
            return null;

        var running = new Running { KeysLeft = keys.Skip(hits).ToList(), Hits = hits };
        foreach (ulong key in keys.Take(hits))
        {
            var entry = _cached.Single(e => e.Key == key);
            entry.Holders++;
            running.Cached.Add(entry);
            running.InOrder.Add(entry);
        }

        var (misses, privateBlocks) = Take(running, firstBlocks);
        _requests.Add(request, running);
        return (hits, misses, privateBlocks);
    }

    public bool TryGrow(long request, int blocks)
    {
        if (blocks > capacity - Used + Kept)
            return false;
        Take(_requests[request], blocks);
        return true;
    }

    private (int Misses, int Private) Take(Running running, int blocks)
    {
        int misses = 0, privateBlocks = 0;
        for (int i = 0; i < blocks; i++)
        {
            if (running.KeysLeft.Count == 0)
            {
                MakeRoom();
                _privateSlots++;
                running.Private++;
                running.InOrder.Add(null);
                privateBlocks++;
                continue;
            }

            ulong key = running.KeysLeft[0];
            running.KeysLeft.RemoveAt(0);
            misses++;
            var existing = _cached.SingleOrDefault(e => e.Key == key);
            MakeRoom();
            if (existing is not null)
            {
                _privateSlots++;
                running.Private++;
                running.InOrder.Add(null);
                continue;
            }
            var entry = new Entry { Key = key, Holders = 1 };
            _cached.Add(entry);
            running.Cached.Add(entry);
            running.InOrder.Add(entry);
        }
        StartedMisses += misses;
        StartedPrivate += privateBlocks;
        PeakHeld = Math.Max(PeakHeld, Used - Kept);
        return (misses, privateBlocks);
    }

    public void Release(long request)
    {
        var running = _requests[request];
        var mine = running.Cached;
        _requests.Remove(request);
        _privateSlots -= running.Private;
        for (int i = mine.Count - 1; i >= 0; i--)
        {
            mine[i].Holders--;
            if (mine[i].Holders == 0)
                mine[i].KeptAt = ++_clock;
        }
    }

    /// <summary>Ends a started request early. Cached blocks past the first <paramref name="keepBlocks"/> are forgotten.</summary>
    public void Release(long request, int keepBlocks)
    {
        var running = _requests[request];
        foreach (var entry in running.InOrder.Skip(keepBlocks).OfType<Entry>())
        {
            _cached.Remove(entry);
            running.Cached.Remove(entry);
        }
        Release(request);
    }

    /// <summary>
    /// The fewest blocks an early release may keep: past the cached prefix, and past every block another
    /// request shares, since a shared block was fully computed.
    /// </summary>
    public int FewestToKeep(long request)
    {
        var running = _requests[request];
        int fewest = running.Hits;
        for (int i = 0; i < running.InOrder.Count; i++)
        {
            if (running.InOrder[i] is { Holders: > 1 })
                fewest = Math.Max(fewest, i + 1);
        }
        return fewest;
    }

    public int BlocksOf(long request) => _requests[request].InOrder.Count;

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
