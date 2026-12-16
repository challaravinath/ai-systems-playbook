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
    public void First_request_misses_everything()
    {
        var cache = Lru(8);

        var got = cache.TryAdmit(1, [10, 11, 12], privateTokens: 2);

        Assert.Equal(new Admission(0, 3, 1), got);
        Assert.Equal((4, 4, 0), cache.Blocks);
    }

    [Fact]
    public void Second_request_reuses_the_shared_prefix()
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
    public void Requests_in_flight_share_blocks()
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
    public void Lookup_stops_at_the_first_miss()
    {
        var cache = Lru(8);
        cache.TryAdmit(1, [10, 11, 12], 0);
        cache.Release(1);

        var got = cache.TryAdmit(2, [99, 11, 12], 0);

        Assert.Equal(new Admission(0, 3, 0), got);
    }

    [Fact]
    public void Release_keeps_cached_blocks_and_empties_private_ones()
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
    public void Deepest_block_is_evicted_first()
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
    public void Empty_blocks_are_used_before_any_eviction()
    {
        var cache = Lru(4);
        cache.TryAdmit(1, [10, 11], 0);
        cache.Release(1);

        cache.TryAdmit(2, [20, 21], 0);

        Assert.Equal(0, cache.Stats.Evictions);
        Assert.True(cache.Contains(10));
    }

    [Fact]
    public void Refusal_changes_nothing_and_tells_the_policy_nothing()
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
    public void Hits_are_never_evicted_for_their_own_request()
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
    public void Policy_calls_follow_the_contract()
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
    public void Cached_key_behind_a_miss_stays_where_it_is()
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
    public void Behind_a_miss_the_block_stays_private_even_if_its_old_copy_is_evicted()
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
    public void Repeated_kept_key_is_counted_once()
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
    public void Misuse_throws()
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
    public void Matches_the_reference_cache(int seed, int capacity)
    {
        var cache = Lru(capacity);
        var reference = new ReferenceCache(capacity, blockSize: 4);
        int admitted = 0;

        foreach (var step in RandomSessions.Steps(seed, 4_000))
        {
            if (step.Release is { } done)
            {
                cache.Release(done);
                reference.Release(done);
                continue;
            }

            var keys = step.Keys;
            var got = cache.TryAdmit(step.Request, keys, step.PrivateTokens);
            var expected = reference.TryAdmit(step.Request, keys, step.PrivateTokens);

            Assert.Equal(expected is null, got is null);
            if (got is { } g && expected is { } e)
            {
                Assert.Equal((e.Hits, e.Misses, e.Private), (g.HitBlocks, g.MissBlocks, g.PrivateBlocks));
                step.Admitted();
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
