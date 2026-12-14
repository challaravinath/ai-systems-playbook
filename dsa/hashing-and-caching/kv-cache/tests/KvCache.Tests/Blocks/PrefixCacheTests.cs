using KvCache.Blocks;
using KvCache.Eviction;

namespace KvCache.Tests.Blocks;

public class PrefixCacheTests
{
    private static PrefixCache Lru(int capacity, int blockSize = 4) => new(capacity, blockSize, new LruPolicy());

    /// <summary>Records every policy call, so tests can check the call contract.</summary>
    private sealed class Recorder : IEvictionPolicy
    {
        private readonly LruPolicy _inner = new();
        public List<string> Calls { get; } = [];
        public int Count => _inner.Count;
        public void OnAccess(ulong key, bool hit) { Calls.Add($"access {key} {(hit ? "hit" : "miss")}"); _inner.OnAccess(key, hit); }
        public void OnKept(int block, ulong key) { Calls.Add($"kept {key}"); _inner.OnKept(block, key); }
        public void OnReused(int block) { Calls.Add($"reused {block}"); _inner.OnReused(block); }
        public bool TryEvict(out int block, out ulong key)
        {
            bool ok = _inner.TryEvict(out block, out key);
            Calls.Add($"evict {key}");
            return ok;
        }
    }

    [Fact]
    public void FirstRequestMissesEverything()
    {
        var cache = Lru(8);

        var got = cache.TryAdmit(1, [10, 11, 12], privateTokens: 2);

        Assert.Equal(new Admission(0, 3, 1), got);
        Assert.Equal((4, 4, 0), cache.Blocks);
    }

    [Fact]
    public void SecondRequestReusesTheSharedPrefix()
    {
        var cache = Lru(8);
        cache.TryAdmit(1, [10, 11, 12], 0);
        cache.Release(1);

        var got = cache.TryAdmit(2, [10, 11, 99], 0);

        Assert.Equal(new Admission(2, 1, 0), got);
        Assert.Equal(2, cache.Stats.HitBlocks);
        Assert.Equal(4, cache.Stats.MissBlocks);
    }

    [Fact]
    public void RequestsInFlightShareBlocks()
    {
        var cache = Lru(8);
        cache.TryAdmit(1, [10, 11], 0);

        var got = cache.TryAdmit(2, [10, 11], 0);

        Assert.Equal(new Admission(2, 0, 0), got);
        Assert.Equal((6, 2, 0), cache.Blocks);
        cache.Release(1);
        Assert.Equal((6, 2, 0), cache.Blocks);
        cache.Release(2);
        Assert.Equal((6, 0, 2), cache.Blocks);
    }

    [Fact]
    public void LookupStopsAtTheFirstMiss()
    {
        var cache = Lru(8);
        cache.TryAdmit(1, [10, 11, 12], 0);
        cache.Release(1);

        var got = cache.TryAdmit(2, [99, 11, 12], 0);

        Assert.Equal(new Admission(0, 3, 0), got);
    }

    [Fact]
    public void ReleaseKeepsCachedBlocksAndEmptiesPrivateOnes()
    {
        var cache = Lru(8);
        cache.TryAdmit(1, [10, 11], privateTokens: 5);

        cache.Release(1);

        Assert.Equal((6, 0, 2), cache.Blocks);
        Assert.True(cache.Contains(10));
        Assert.True(cache.Contains(11));
    }

    /// <summary>vLLM frees a request's blocks last first, so LRU gives up its deepest block before its first.</summary>
    [Fact]
    public void DeepestBlockIsEvictedFirst()
    {
        var cache = Lru(3);
        cache.TryAdmit(1, [10, 11, 12], 0);
        cache.Release(1);

        cache.TryAdmit(2, [20], 0);

        Assert.False(cache.Contains(12));
        Assert.True(cache.Contains(10));
        Assert.True(cache.Contains(11));
        Assert.Equal(1, cache.Stats.Evictions);
    }

    [Fact]
    public void EmptyBlocksAreUsedBeforeAnyEviction()
    {
        var cache = Lru(4);
        cache.TryAdmit(1, [10, 11], 0);
        cache.Release(1);

        cache.TryAdmit(2, [20, 21], 0);

        Assert.Equal(0, cache.Stats.Evictions);
        Assert.True(cache.Contains(10));
    }

    [Fact]
    public void RefusalChangesNothingAndTellsThePolicyNothing()
    {
        var policy = new Recorder();
        var cache = new PrefixCache(3, 4, policy);
        cache.TryAdmit(1, [10, 11], 0);
        var before = (cache.Blocks, cache.Stats.HitBlocks, cache.Stats.MissBlocks, policy.Calls.Count);

        var got = cache.TryAdmit(2, [20, 21], 0);

        Assert.Null(got);
        Assert.Equal(before, (cache.Blocks, cache.Stats.HitBlocks, cache.Stats.MissBlocks, policy.Calls.Count));
        Assert.Equal(1, cache.Stats.Refused);
    }

    /// <summary>A block this request reuses can't be evicted to make room for the same request.</summary>
    [Fact]
    public void HitsAreNeverEvictedForTheirOwnRequest()
    {
        var cache = Lru(3);
        cache.TryAdmit(1, [10, 11], 0);
        cache.Release(1);

        Assert.Null(cache.TryAdmit(2, [10, 11, 12, 13], 0));
        var got = cache.TryAdmit(3, [10, 11, 12], 0);

        Assert.Equal(new Admission(2, 1, 0), got);
        Assert.Equal(0, cache.Stats.Evictions);
    }

    [Fact]
    public void PolicyCallsFollowTheContract()
    {
        var policy = new Recorder();
        var cache = new PrefixCache(3, 4, policy);
        cache.TryAdmit(1, [10, 11], 0);
        cache.Release(1);

        cache.TryAdmit(2, [10, 20, 21], 0);

        Assert.Equal(
            [
                "access 10 miss", "access 11 miss",
                "kept 11", "kept 10",
                "access 10 hit", "reused 0",
                "access 20 miss",
                "access 21 miss", "evict 11",
            ],
            policy.Calls);
    }

    /// <summary>Evicts the block kept most recently. Under LRU with last-block-first release a parent is never
    /// evicted before its child; this policy does it, to reach the case below.</summary>
    private sealed class NewestFirst : IEvictionPolicy
    {
        private readonly List<(int Block, ulong Key)> _kept = [];
        public int Count => _kept.Count;
        public void OnAccess(ulong key, bool hit) { }
        public void OnKept(int block, ulong key) => _kept.Add((block, key));
        public void OnReused(int block) => _kept.RemoveAll(k => k.Block == block);
        public bool TryEvict(out int block, out ulong key)
        {
            (block, key) = _kept[^1];
            _kept.RemoveAt(_kept.Count - 1);
            return true;
        }
    }

    /// <summary>
    /// A key after the first miss can still be cached when its parent was evicted. That copy can't be used now,
    /// so it's left alone and this request's block for the key stays private. Once the parent is cached again,
    /// the copy is reachable and both blocks hit.
    /// </summary>
    [Fact]
    public void CachedKeyBehindAMissStaysWhereItIs()
    {
        var cache = new PrefixCache(3, 4, new NewestFirst());
        cache.TryAdmit(1, [10, 11], 0);
        cache.Release(1);                  // kept 11, then 10
        cache.TryAdmit(2, [20, 21], 0);    // 21 evicts 10: 11 is now cached behind a missing parent
        cache.Release(2);
        Assert.False(cache.Contains(10));
        Assert.True(cache.Contains(11));

        var got = cache.TryAdmit(3, [10, 11], 0);

        Assert.Equal(new Admission(0, 2, 0), got);
        Assert.True(cache.Contains(11));
        Assert.Equal((0, 2, 1), cache.Blocks);
        cache.Release(3);
        Assert.Equal(new Admission(2, 0, 0), cache.TryAdmit(4, [10, 11], 0));
    }

    /// <summary>
    /// The same rule when the request's own eviction takes the old copy. Whether the block is private is decided
    /// when the key is looked at, while the old copy is still cached, so the new block stays private and the key
    /// is simply gone. Caching the new block instead would put a key in the cache that the policy was told about
    /// only as a cached key, just before evicting it.
    /// </summary>
    [Fact]
    public void BehindAMissTheBlockStaysPrivateEvenIfItsOldCopyIsEvicted()
    {
        var cache = Lru(3);
        cache.TryAdmit(1, [1, 2], 0);
        cache.Release(1);                  // kept 2, 1
        cache.TryAdmit(2, [3], 0);
        cache.Release(2);                  // kept 2, 1, 3
        cache.TryAdmit(3, [2], 0);
        cache.Release(3);                  // kept 1, 3, 2
        cache.TryAdmit(4, [4], 0);         // evicts 1
        cache.Release(4);                  // kept 3, 2, 4: 2 is cached behind a missing parent

        var got = cache.TryAdmit(5, [1, 2], 0);    // 1 evicts 3, then 2's block evicts the old 2

        Assert.Equal(new Admission(0, 2, 0), got);
        Assert.False(cache.Contains(2));
        Assert.Equal(2, cache.CachedBlocks);
        cache.Release(5);
        Assert.Equal((1, 0, 2), cache.Blocks);
    }

    /// <summary>A repeated key (only a hash collision makes one) is reused twice but counted once against capacity.</summary>
    [Fact]
    public void RepeatedKeptKeyIsCountedOnce()
    {
        var cache = Lru(3);
        cache.TryAdmit(1, [10], 0);
        cache.Release(1);

        var got = cache.TryAdmit(2, [10, 10, 20, 21], 0);

        Assert.Equal(new Admission(2, 2, 0), got);
        Assert.Equal((0, 3, 0), cache.Blocks);
        cache.Release(2);
        Assert.Equal((0, 0, 3), cache.Blocks);
    }

    [Fact]
    public void MisuseThrows()
    {
        var cache = Lru(4);
        cache.TryAdmit(1, [10], 0);

        Assert.Throws<InvalidOperationException>(() => cache.TryAdmit(1, [11], 0));
        Assert.Throws<KeyNotFoundException>(() => cache.Release(9));
        Assert.Throws<ArgumentOutOfRangeException>(() => cache.TryAdmit(2, [11], -1));
    }

    /// <summary>
    /// The answer key: random sessions that resend growing prefixes, against the plain reference cache.
    /// Every admission, every refusal and every eviction count must match, and the blocks must add up.
    /// </summary>
    [Theory]
    [InlineData(1, 6)]
    [InlineData(2, 12)]
    [InlineData(3, 30)]
    public void MatchesTheReferenceCache(int seed, int capacity)
    {
        var cache = Lru(capacity);
        var reference = new ReferenceCache(capacity, blockSize: 4);
        var rng = new Random(seed);
        var sessions = Enumerable.Range(0, 5).Select(s => new List<ulong> { (ulong)(1000 * (s + 1)) }).ToList();
        var live = new List<long>();
        long next = 0;
        int admitted = 0;

        for (int step = 0; step < 4_000; step++)
        {
            if (live.Count > 0 && (live.Count >= 3 || rng.Next(2) == 0))
            {
                long done = live[rng.Next(live.Count)];
                cache.Release(done);
                reference.Release(done);
                live.Remove(done);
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
            int privateTokens = rng.Next(0, 9);

            long request = next++;
            var got = cache.TryAdmit(request, keys, privateTokens);
            var expected = reference.TryAdmit(request, keys, privateTokens);

            Assert.Equal(expected is null, got is null);
            if (got is { } g && expected is { } e)
            {
                Assert.Equal((e.Hits, e.Misses, e.Private), (g.HitBlocks, g.MissBlocks, g.PrivateBlocks));
                live.Add(request);
                admitted++;
            }

            Assert.Equal(reference.Evictions, cache.Stats.Evictions);
            Assert.All(keys, k => Assert.Equal(reference.Contains(k), cache.Contains(k)));
            Assert.Equal(reference.CachedCount, cache.CachedBlocks);
            var (empty, held, kept) = cache.Blocks;
            Assert.Equal(capacity, empty + held + kept);
            Assert.Equal(reference.Kept, kept);
            Assert.Equal(capacity - reference.Used, empty);
        }

        Assert.True(admitted > 1_000, $"only {admitted} admitted");
        Assert.True(cache.Stats.HitBlocks > 500, $"only {cache.Stats.HitBlocks} hit blocks");
        Assert.True(cache.Stats.Evictions > 100, $"only {cache.Stats.Evictions} evictions");
    }
}
