using KvCache.Blocks;
using KvCache.Eviction;

namespace KvCache.Tests.Blocks;

/// <summary>Starting a request with part of its blocks and growing it step by step, as a scheduler does.</summary>
public class PrefixCacheGrowTests
{
    private static PrefixCache Lru(int capacity, int blockSize = 4) => new(capacity, blockSize, new LruPolicy());

    [Fact]
    public void A_start_takes_the_cached_prefix_and_only_the_first_new_blocks()
    {
        var cache = Lru(8);
        cache.TryAdmit(0, [1, 2, 3], 0);
        cache.Release(0);

        var got = cache.TryStart(1, [1, 2, 3, 4, 5], firstBlocks: 1);

        Assert.Equal(new Admission(3, 1, 0), got);
        Assert.True(cache.Contains(4));
        Assert.False(cache.Contains(5));
        Assert.Equal((4, 4, 0), cache.Blocks);
        Assert.Equal(5 + 3, cache.Stats.BlocksLookedUp);
    }

    [Fact]
    public void Growth_follows_the_prompt_keys_and_then_goes_private()
    {
        var cache = Lru(8);
        cache.TryStart(0, [1, 2], firstBlocks: 1);

        Assert.True(cache.TryGrow(0, 2));

        Assert.True(cache.Contains(2));
        Assert.Equal(2, cache.CachedBlocks);
        Assert.Equal((5, 3, 0), cache.Blocks);
        Assert.Equal((2L, 1L), (cache.Stats.MissBlocks, cache.Stats.PrivateBlocks));
        Assert.Equal(1, cache.Stats.Admitted);
        Assert.Equal(3, cache.Stats.PeakHeld);
    }

    [Fact]
    public void Growth_uses_empty_blocks_first_then_evicts_kept_ones_but_never_blocks_in_use()
    {
        var cache = Lru(4);
        cache.TryAdmit(0, [1, 2], 0);
        cache.Release(0);
        cache.TryStart(1, [9], firstBlocks: 1);
        Assert.Equal(3, cache.AvailableBlocks);

        Assert.True(cache.TryGrow(1, 2));

        Assert.Equal(1, cache.Stats.Evictions);
        Assert.True(cache.Contains(1));
        Assert.False(cache.Contains(2));
        Assert.Equal(1, cache.AvailableBlocks);
        Assert.False(cache.TryGrow(1, 2));
    }

    [Fact]
    public void Growth_reports_each_key_to_the_policy_before_taking_its_block()
    {
        var policy = new CountingPolicy();
        var cache = new PrefixCache(2, 4, policy);
        cache.TryAdmit(0, [1, 2], 0);
        cache.Release(0);
        cache.TryStart(1, [7, 8], firstBlocks: 0);
        policy.Log.Clear();

        Assert.True(cache.TryGrow(1, 2));

        // Released last block first, so LRU gives up key 2 before key 1.
        Assert.Equal(["access 7 miss", "evict 2", "access 8 miss", "evict 1"], policy.Log);
    }

    [Fact]
    public void A_grow_that_cannot_fit_changes_nothing_and_is_not_a_refusal()
    {
        var policy = new CountingPolicy();
        var cache = new PrefixCache(3, 4, policy);
        cache.TryStart(0, [1, 2, 3, 4], firstBlocks: 3);
        var stats = cache.Stats;
        int calls = policy.Calls;

        Assert.False(cache.TryGrow(0, 1));

        Assert.Equal(stats, cache.Stats);
        Assert.Equal(0, cache.Stats.Refused);
        Assert.Equal(calls, policy.Calls);
        Assert.False(cache.Contains(4));
        Assert.True(cache.TryGrow(0, 0));
    }

    [Fact]
    public void A_start_that_cannot_fit_is_refused_and_changes_nothing()
    {
        var cache = Lru(2);
        cache.TryAdmit(0, [1], 0);
        cache.Release(0);

        // Key 1 is a kept hit, so only one block is left for new ones.
        Assert.Null(cache.TryStart(1, [1, 2], firstBlocks: 2));

        Assert.Equal(1, cache.Stats.Refused);
        Assert.Equal((1, 0, 1), cache.Blocks);
        Assert.NotNull(cache.TryStart(1, [1, 2], firstBlocks: 1));
    }

    [Fact]
    public void Releasing_a_half_grown_request_never_caches_its_untaken_keys()
    {
        var cache = Lru(8);
        cache.TryStart(0, [1, 2, 3], firstBlocks: 1);

        cache.Release(0);

        Assert.True(cache.Contains(1));
        Assert.False(cache.Contains(2));
        Assert.Equal((7, 0, 1), cache.Blocks);
        Assert.Equal(new Admission(1, 2, 0), cache.TryStart(1, [1, 2, 3], firstBlocks: 2));
    }

    [Fact]
    public void A_key_cached_meanwhile_by_another_request_stays_private_here()
    {
        var cache = Lru(8);
        cache.TryStart(0, [1, 2], firstBlocks: 1);
        cache.TryAdmit(1, [1, 2], 0);

        Assert.True(cache.TryGrow(0, 1));

        Assert.Equal(2, cache.CachedBlocks);
        Assert.Equal((5, 3, 0), cache.Blocks);
    }

    [Fact]
    public void Lookup_finds_the_cached_prefix_and_changes_nothing()
    {
        var policy = new CountingPolicy();
        var cache = new PrefixCache(8, 4, policy);
        cache.TryAdmit(0, [1, 2, 3], 0);
        cache.Release(0);
        var before = (cache.Stats, policy.Calls, cache.Blocks);

        Assert.Equal(new PrefixLookup(2, 0), cache.Lookup([1, 2, 9, 3]));
        Assert.Equal(new PrefixLookup(0, 0), cache.Lookup([9, 1]));
        Assert.Equal(new PrefixLookup(0, 0), cache.Lookup([]));

        Assert.Equal(before, (cache.Stats, policy.Calls, cache.Blocks));
        Assert.Throws<ArgumentNullException>(() => cache.Lookup(null!));
    }

    [Fact]
    public void A_start_reuses_no_more_than_the_limit_and_computes_the_rest()
    {
        // Request 0 holds keys 1 and 2, but only part of key 2's block is scheduled, so request 1 may reuse
        // key 1 alone. Key 2 is cached already, so request 1 gets a private copy; key 3 is new and is cached.
        var cache = Lru(8);
        cache.TryStart(0, [1, 2, 3], firstBlocks: 2);

        Assert.Equal(new Admission(1, 2, 0), cache.TryStart(1, [1, 2, 3], firstBlocks: 2, maxReused: 1));

        Assert.Equal(3, cache.CachedBlocks);
        Assert.Equal((4, 4, 0), cache.Blocks);
        Assert.Equal((1L, 4L, 0L), (cache.Stats.HitBlocks, cache.Stats.MissBlocks, cache.Stats.PrivateBlocks));
    }

    [Fact]
    public void A_limit_of_zero_reuses_nothing_and_leaves_the_cached_copy_alone()
    {
        var cache = Lru(4);
        cache.TryAdmit(0, [1], 0);
        cache.Release(0);

        Assert.Equal(new Admission(0, 1, 0), cache.TryStart(1, [1], firstBlocks: 1, maxReused: 0));

        Assert.True(cache.Contains(1));
        Assert.Equal((2, 1, 1), cache.Blocks);
    }

    [Fact]
    public void A_limit_at_or_above_the_cached_prefix_changes_nothing()
    {
        var limited = Lru(8);
        var plain = Lru(8);
        foreach (var cache in new[] { limited, plain })
        {
            cache.TryAdmit(0, [1, 2], 0);
            cache.Release(0);
        }

        Assert.Equal(plain.TryStart(1, [1, 2, 3], firstBlocks: 1), limited.TryStart(1, [1, 2, 3], firstBlocks: 1, maxReused: 2));
        Assert.Equal((plain.Stats, plain.Blocks), (limited.Stats, limited.Blocks));
    }

    [Fact]
    public void Misuse_throws()
    {
        var cache = Lru(4);
        cache.TryStart(0, [1], 1);

        Assert.Throws<InvalidOperationException>(() => cache.TryStart(0, [2], 1));
        Assert.Throws<ArgumentNullException>(() => cache.TryStart(1, null!, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => cache.TryStart(1, [2], -1));
        Assert.Throws<ArgumentOutOfRangeException>(() => cache.TryStart(1, [2], 1, maxReused: -1));
        Assert.Throws<KeyNotFoundException>(() => cache.TryGrow(7, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => cache.TryGrow(0, -1));
    }

    /// <summary>
    /// Admitting is starting with every block. Started with the misses plus the private blocks, a request must
    /// leave the cache exactly as an admission does, refusals included. The hits are found by walking the keys
    /// while the cache contains them, which is the lookup rule.
    /// </summary>
    [Theory]
    [InlineData(1, 6, false)]
    [InlineData(2, 12, false)]
    [InlineData(1, 6, true)]
    [InlineData(2, 12, true)]
    public void Starting_with_every_block_is_admitting(int seed, int capacity, bool arc)
    {
        PrefixCache Make() => arc ? new(capacity, 4, new ArcPolicy(capacity)) : Lru(capacity);
        var admitted = Make();
        var started = Make();

        foreach (var step in RandomSessions.Steps(seed, 3_000))
        {
            if (step.Release is { } done)
            {
                admitted.Release(done);
                started.Release(done);
                continue;
            }

            int hits = step.Keys.TakeWhile(started.Contains).Count();
            int privateBlocks = (step.PrivateTokens + 3) / 4;
            var a = admitted.TryAdmit(step.Request, step.Keys, step.PrivateTokens);
            var s = started.TryStart(step.Request, step.Keys, step.Keys.Count - hits + privateBlocks);

            Assert.Equal(a, s);
            Assert.Equal(admitted.Stats, started.Stats);
            Assert.Equal(admitted.Blocks, started.Blocks);
            if (a is not null)
                step.Admitted();
        }

        Assert.True(admitted.Stats.Evictions > 100, $"only {admitted.Stats.Evictions} evictions");
        Assert.True(admitted.Stats.Refused > 10, $"only {admitted.Stats.Refused} refusals");
    }

    /// <summary>
    /// The answer key for the step-by-step path: requests start with a few blocks and grow at random, against
    /// the plain reference cache. Every start, every grow and every eviction must match.
    /// </summary>
    [Theory]
    [InlineData(1, 6, 500)]
    [InlineData(2, 12, 200)]
    [InlineData(3, 30, 5)]
    public void Matches_the_reference_cache_when_requests_grow(int seed, int capacity, int minFailedGrows)
    {
        var cache = Lru(capacity);
        var reference = new ReferenceCache(capacity, blockSize: 4);
        var rng = new Random(seed + 100);
        var limits = new Random(seed + 200);
        var running = new List<long>();
        int grows = 0, failedGrows = 0, limitedStarts = 0;

        foreach (var step in RandomSessions.Steps(seed, 4_000))
        {
            if (step.Release is { } done)
            {
                cache.Release(done);
                reference.Release(done);
                running.Remove(done);
            }
            else
            {
                int first = rng.Next(0, 3);
                // Half the starts may reuse only part of the cached prefix, as when a block is half computed.
                int limit = limits.Next(2) == 0 ? int.MaxValue : limits.Next(0, step.Keys.Count + 1);
                int cachedPrefix = cache.Lookup(step.Keys).OnGpu;
                var got = cache.TryStart(step.Request, step.Keys, first, limit);
                var expected = reference.TryStart(step.Request, step.Keys, first, limit);
                Assert.Equal(expected is null, got is null);
                if (got is { } g && expected is { } e)
                {
                    Assert.Equal((e.Hits, e.Misses, e.Private), (g.HitBlocks, g.MissBlocks, g.PrivateBlocks));
                    Assert.Equal(Math.Min(cachedPrefix, limit), g.HitBlocks);
                    if (limit < cachedPrefix)
                        limitedStarts++;
                    step.Admitted();
                    running.Add(step.Request);
                }
            }

            if (running.Count > 0)
            {
                long request = running[rng.Next(running.Count)];
                int more = rng.Next(1, 4);
                bool grew = cache.TryGrow(request, more);
                Assert.Equal(reference.TryGrow(request, more), grew);
                grows++;
                if (!grew)
                    failedGrows++;
            }

            Assert.Equal(reference.Evictions, cache.Stats.Evictions);
            Assert.Equal(reference.CachedCount, cache.CachedBlocks);
            Assert.Equal((reference.StartedMisses, reference.StartedPrivate), (cache.Stats.MissBlocks, cache.Stats.PrivateBlocks));
            Assert.Equal(reference.PeakHeld, cache.Stats.PeakHeld);
            Assert.All(step.Keys, k => Assert.Equal(reference.Contains(k), cache.Contains(k)));
            Assert.All(reference.EvictedKeys.TakeLast(3), k => Assert.Equal(reference.Contains(k), cache.Contains(k)));
            var (empty, held, kept) = cache.Blocks;
            Assert.Equal(capacity, empty + held + kept);
            Assert.Equal(reference.Kept, kept);
            Assert.Equal(capacity - reference.Used, empty);
            Assert.Equal(empty + kept, cache.AvailableBlocks);
        }

        Assert.Equal(reference.EvictedKeys.Count, cache.Stats.Evictions);
        Assert.True(cache.Stats.Evictions > 100, $"only {cache.Stats.Evictions} evictions");
        // Observed for capacities 6, 12 and 30, 1,337, 500 and 7 failed grows, and 139, 227 and 516 limited starts.
        Assert.True(failedGrows > minFailedGrows && grows - failedGrows > 1_000, $"{grows} grows, {failedGrows} failed");
        Assert.True(limitedStarts > 50, $"only {limitedStarts} starts were cut by the limit");
    }

    private sealed class CountingPolicy : IEvictionPolicy
    {
        private readonly LruPolicy _inner = new();
        public List<string> Log { get; } = [];
        public int Calls { get; private set; }
        public int Count => _inner.Count;
        public void OnAccess(ulong key, bool hit) { Calls++; Log.Add($"access {key} {(hit ? "hit" : "miss")}"); _inner.OnAccess(key, hit); }
        public void OnKept(int block, ulong key) { Calls++; Log.Add($"kept {key}"); _inner.OnKept(block, key); }
        public void OnReused(int block) { Calls++; Log.Add($"reused {block}"); _inner.OnReused(block); }
        public bool TryEvict(out int block, out ulong key)
        {
            Calls++;
            bool ok = _inner.TryEvict(out block, out key);
            Log.Add($"evict {key}");
            return ok;
        }
    }
}
