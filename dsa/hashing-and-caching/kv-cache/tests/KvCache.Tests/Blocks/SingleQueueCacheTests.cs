using KvCache.Blocks;
using KvCache.Eviction;

namespace KvCache.Tests.Blocks;

public class SingleQueueCacheTests
{
    /// <summary>
    /// The answer key: vLLM's free order written plainly. A list of free blocks in queue order, a dictionary
    /// of keys, linear scans, no linked-list nodes.
    /// </summary>
    private sealed class PlainQueue(int capacity, int blockSize)
    {
        private readonly List<int> _free = Enumerable.Range(0, capacity).ToList();
        private readonly int[] _refs = new int[capacity];
        private readonly Dictionary<ulong, int> _blockOf = [];
        private readonly Dictionary<long, List<int>> _requests = [];
        public long Evictions, Refused, Hits, Misses, Private, LookedUp;
        public int PeakHeld;

        public IReadOnlyList<int> FreeOrder => _free;
        public bool Contains(ulong key) => _blockOf.ContainsKey(key);
        public int CachedCount => _blockOf.Count;
        public int FreeCount => _free.Count;

        public (int, int, int)? TryAdmit(long request, IReadOnlyList<ulong> keys, int privateTokens)
        {
            int hits = 0;
            while (hits < keys.Count && _blockOf.ContainsKey(keys[hits]))
                hits++;
            int privateBlocks = (privateTokens + blockSize - 1) / blockSize;
            int keptHits = keys.Take(hits).Select(k => _blockOf[k]).Distinct().Count(b => _refs[b] == 0);
            if (keys.Count - hits + privateBlocks > _free.Count - keptHits)
            {
                Refused++;
                return null;
            }

            var mine = new List<int>();
            foreach (ulong key in keys.Take(hits))
            {
                int block = _blockOf[key];
                _free.Remove(block);
                _refs[block]++;
                mine.Add(block);
            }
            foreach (ulong key in keys.Skip(hits))
            {
                bool cachedAlready = _blockOf.ContainsKey(key);
                int block = Head();
                if (!cachedAlready)
                    _blockOf.Add(key, block);
                mine.Add(block);
            }
            for (int i = 0; i < privateBlocks; i++)
                mine.Add(Head());

            _requests.Add(request, mine);
            Hits += hits;
            Misses += keys.Count - hits;
            Private += privateBlocks;
            LookedUp += keys.Count;
            PeakHeld = Math.Max(PeakHeld, _refs.Count(r => r > 0));
            return (hits, keys.Count - hits, privateBlocks);
        }

        public void Release(long request)
        {
            var mine = _requests[request];
            _requests.Remove(request);
            for (int i = mine.Count - 1; i >= 0; i--)
            {
                if (--_refs[mine[i]] == 0)
                    _free.Add(mine[i]);
            }
        }

        private int Head()
        {
            int block = _free[0];
            _free.RemoveAt(0);
            var cachedKey = _blockOf.Where(p => p.Value == block).Select(p => (ulong?)p.Key).SingleOrDefault();
            if (cachedKey is { } key)
            {
                _blockOf.Remove(key);
                Evictions++;
            }
            _refs[block] = 1;
            return block;
        }
    }

    /// <summary>
    /// The PrefixCache rule, same here: a key cached behind the first miss gets a private block, even when the
    /// queue head handed to it is the old copy of that key. Queue states are written after each step.
    /// </summary>
    [Fact]
    public void BehindAMissTheBlockStaysPrivateEvenIfItsOldCopyIsAtTheHead()
    {
        var cache = new SingleQueueCache(capacity: 3, blockSize: 4);
        cache.TryAdmit(1, [1, 2], 0);
        cache.Release(1);                  // empty, 2, 1
        cache.TryAdmit(2, [3], 0);
        cache.Release(2);                  // 2, 1, 3
        cache.TryAdmit(3, [2], 0);
        cache.Release(3);                  // 1, 3, 2
        cache.TryAdmit(4, [4], 0);         // evicts 1
        cache.Release(4);                  // 3, 2, 4: 2 is cached behind a missing parent

        var got = cache.TryAdmit(5, [1, 2], 0);    // 1 takes 3's block, then 2 is handed the old 2

        Assert.Equal(new Admission(0, 2, 0), got);
        Assert.False(cache.Contains(2));
        Assert.Equal(2, cache.CachedBlocks);
    }

    /// <summary>
    /// The one difference from PrefixCache, step by step. Capacity 4. Request 1 caches keys 10 and 11; request 2
    /// caches 20 and has one private block, which goes back to the queue empty. Request 3 needs one block:
    /// the single queue takes the head, block 1 holding key 11, and evicts it, though an empty block waits
    /// behind it. PrefixCache takes the empty block and keeps 11.
    /// </summary>
    [Fact]
    public void HeadIsEvictedEvenWithAnEmptyBlockWaiting()
    {
        var single = new SingleQueueCache(capacity: 4, blockSize: 4);
        var emptyFirst = new PrefixCache(capacity: 4, blockSize: 4, new LruPolicy());
        foreach (IBlockManager cache in new IBlockManager[] { single, emptyFirst })
        {
            cache.TryAdmit(1, [10, 11], 0);
            cache.Release(1);
            cache.TryAdmit(2, [20], privateTokens: 3);
            cache.Release(2);
            cache.TryAdmit(3, [30], 0);
        }

        Assert.False(single.Contains(11));
        Assert.Equal(1, single.Stats.Evictions);
        Assert.Equal(1, single.Blocks.Empty);

        Assert.True(emptyFirst.Contains(11));
        Assert.Equal(0, emptyFirst.Stats.Evictions);
    }

    [Fact]
    public void FreshQueueHandsOutBlocksInIdOrderAndReusesPrefixes()
    {
        var cache = new SingleQueueCache(capacity: 8, blockSize: 4);

        Assert.Equal(new Admission(0, 3, 1), cache.TryAdmit(1, [10, 11, 12], privateTokens: 2));
        Assert.Equal([4, 5, 6, 7], cache.FreeOrder);
        cache.Release(1);
        Assert.Equal([4, 5, 6, 7, 3, 2, 1, 0], cache.FreeOrder);  // last block first: private 3, then 12, 11, 10
        Assert.Equal(new Admission(2, 1, 0), cache.TryAdmit(2, [10, 11, 99], 0));
        Assert.Equal((4, 3, 1), cache.Blocks);
        Assert.Equal([5, 6, 7, 3, 2], cache.FreeOrder);  // 99 took the head, block 4; hits 0 and 1 left the queue  // 10 and 11 reused, 99 new; 12 is still kept
        Assert.True(cache.Contains(12));
    }

    [Fact]
    public void RefusalChangesNothing()
    {
        var cache = new SingleQueueCache(capacity: 3, blockSize: 4);
        cache.TryAdmit(1, [10, 11], 0);
        var before = (cache.Blocks, cache.CachedBlocks, cache.Stats.Evictions);

        Assert.Null(cache.TryAdmit(2, [20, 21], 0));

        Assert.Equal(before, (cache.Blocks, cache.CachedBlocks, cache.Stats.Evictions));
        Assert.Equal(1, cache.Stats.Refused);
    }

    /// <summary>A reused kept block leaves the queue, so it can't also count as room for this request's misses.</summary>
    [Fact]
    public void ReusedKeptBlockIsNotCountedAsRoom()
    {
        var cache = new SingleQueueCache(capacity: 3, blockSize: 4);
        cache.TryAdmit(1, [10, 11], 0);
        cache.Release(1);

        Assert.Null(cache.TryAdmit(2, [10, 11, 20, 21], 0));
        Assert.Equal(new Admission(2, 1, 0), cache.TryAdmit(3, [10, 11, 20], 0));
        Assert.Equal(0, cache.Stats.Evictions);
    }

    /// <summary>
    /// With room for everything nothing is ever evicted, so the free order can't matter and the single queue
    /// must give exactly PrefixCache's results. PrefixCache has its own answer key, so this check doesn't
    /// share PlainQueue's assumptions.
    /// </summary>
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void WithoutEvictionsItMatchesPrefixCache(int seed)
    {
        var single = new SingleQueueCache(capacity: 10_000, blockSize: 4);
        var emptyFirst = new PrefixCache(capacity: 10_000, blockSize: 4, new LruPolicy());

        foreach (var step in RandomSessions.Steps(seed, 3_000))
        {
            if (step.Release is { } done)
            {
                single.Release(done);
                emptyFirst.Release(done);
                continue;
            }
            Assert.Equal(
                emptyFirst.TryAdmit(step.Request, step.Keys, step.PrivateTokens),
                single.TryAdmit(step.Request, step.Keys, step.PrivateTokens));
            step.Admitted();
            Assert.Equal(emptyFirst.Blocks, single.Blocks);
        }

        Assert.Equal(emptyFirst.Stats, single.Stats);
        Assert.Equal(0, single.Stats.Evictions);
        Assert.True(single.Stats.HitBlocks > 1_000);
    }

    [Fact]
    public void MisuseThrows()
    {
        var cache = new SingleQueueCache(capacity: 4, blockSize: 4);
        cache.TryAdmit(1, [10], 0);

        Assert.Throws<InvalidOperationException>(() => cache.TryAdmit(1, [11], 0));
        Assert.Throws<KeyNotFoundException>(() => cache.Release(9));
        Assert.Throws<ArgumentOutOfRangeException>(() => new SingleQueueCache(0, 4));
    }

    /// <summary>Random sessions against the plain queue: every admission, eviction and cached key must match.</summary>
    [Theory]
    [InlineData(1, 6)]
    [InlineData(2, 12)]
    [InlineData(3, 30)]
    public void MatchesThePlainQueue(int seed, int capacity)
    {
        var cache = new SingleQueueCache(capacity, blockSize: 4);
        var plain = new PlainQueue(capacity, blockSize: 4);
        int admitted = 0;

        foreach (var step in RandomSessions.Steps(seed, 4_000))
        {
            if (step.Release is { } done)
            {
                cache.Release(done);
                plain.Release(done);
                continue;
            }

            var got = cache.TryAdmit(step.Request, step.Keys, step.PrivateTokens);
            var expected = plain.TryAdmit(step.Request, step.Keys, step.PrivateTokens);
            Assert.Equal(expected is null, got is null);
            if (got is { } g && expected is { } e)
            {
                Assert.Equal(e, (g.HitBlocks, g.MissBlocks, g.PrivateBlocks));
                step.Admitted();
                admitted++;
            }

            Assert.Equal(plain.FreeOrder, cache.FreeOrder);
            Assert.Equal(
                (plain.Evictions, plain.Refused, plain.Hits, plain.Misses, plain.Private, plain.LookedUp, plain.PeakHeld),
                (cache.Stats.Evictions, cache.Stats.Refused, cache.Stats.HitBlocks, cache.Stats.MissBlocks,
                 cache.Stats.PrivateBlocks, cache.Stats.BlocksLookedUp, cache.Stats.PeakHeld));
            Assert.Equal(plain.CachedCount, cache.CachedBlocks);
            Assert.All(step.Keys, k => Assert.Equal(plain.Contains(k), cache.Contains(k)));
            var (empty, held, kept) = cache.Blocks;
            Assert.Equal(capacity, empty + held + kept);
            Assert.Equal(plain.FreeCount, empty + kept);
        }

        Assert.True(admitted > 1_000, $"only {admitted} admitted");
        Assert.True(cache.Stats.Evictions > 100, $"only {cache.Stats.Evictions} evictions");
    }
}

/// <summary>
/// The random workload for the single-queue tests (PrefixCacheTests keeps its own copy of the same idea): 5 sessions that resend a growing prefix, sometimes start
/// over, sometimes change a key or repeat one, with up to 3 requests in flight.
/// </summary>
internal static class RandomSessions
{
    internal sealed class Step
    {
        private readonly List<long> _live;
        internal Step(List<long> live) => _live = live;
        public long? Release { get; init; }
        public long Request { get; init; }
        public List<ulong> Keys { get; init; } = [];
        public int PrivateTokens { get; init; }
        public void Admitted() => _live.Add(Request);
    }

    public static IEnumerable<Step> Steps(int seed, int count)
    {
        var rng = new Random(seed);
        var sessions = Enumerable.Range(0, 5).Select(s => new List<ulong> { (ulong)(1000 * (s + 1)) }).ToList();
        var live = new List<long>();
        long next = 0;

        for (int i = 0; i < count; i++)
        {
            if (live.Count > 0 && (live.Count >= 3 || rng.Next(2) == 0))
            {
                long done = live[rng.Next(live.Count)];
                live.Remove(done);
                yield return new Step(live) { Release = done };
                continue;
            }

            var session = sessions[rng.Next(sessions.Count)];
            if (rng.Next(4) == 0)
                session.Add(session[^1] + 1);
            if (rng.Next(10) == 0)
                session.RemoveRange(1, session.Count - 1);
            var keys = session.ToList();
            if (rng.Next(5) == 0)
                keys[rng.Next(keys.Count)] += 500;
            if (rng.Next(20) == 0)
                keys.Insert(rng.Next(keys.Count + 1), keys[rng.Next(keys.Count)]);

            yield return new Step(live) { Request = next++, Keys = keys, PrivateTokens = rng.Next(0, 9) };
        }
    }
}
