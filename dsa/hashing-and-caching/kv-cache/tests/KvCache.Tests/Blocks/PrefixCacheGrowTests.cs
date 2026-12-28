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
    public void An_early_release_forgets_the_key_of_a_block_not_fully_computed()
    {
        var cache = Lru(8);
        cache.TryStart(0, [1, 2, 3], firstBlocks: 3);

        // Pre-empted with two blocks computed and the third half done.
        cache.Release(0, keepBlocks: 2);

        Assert.True(cache.Contains(1) && cache.Contains(2));
        Assert.False(cache.Contains(3));
        Assert.Equal((6, 0, 2), cache.Blocks);
        Assert.Equal(new Admission(2, 1, 0), cache.TryStart(1, [1, 2, 3], firstBlocks: 1));
    }

    [Fact]
    public void A_forgotten_block_is_emptied_and_never_handed_to_the_policy()
    {
        var policy = new CountingPolicy();
        var cache = new PrefixCache(3, 4, policy);
        cache.TryAdmit(9, [7], 0);
        cache.Release(9);
        cache.TryStart(0, [1, 2], firstBlocks: 2);
        policy.Log.Clear();

        cache.Release(0, keepBlocks: 1);

        Assert.Equal(["forgotten 2", "kept 1"], policy.Log);
        Assert.Equal((1, 0, 2), cache.Blocks);
        // The emptied block is used before key 7 or key 1 is evicted.
        Assert.NotNull(cache.TryStart(1, [5], firstBlocks: 1));
        Assert.Equal(0, cache.Stats.Evictions);
        Assert.True(cache.Contains(7) && cache.Contains(1));
    }

    [Fact]
    public void An_early_release_empties_private_blocks_and_keeps_the_cached_prefix()
    {
        var cache = Lru(8);
        cache.TryAdmit(9, [1], 0);
        cache.Release(9);
        cache.TryStart(0, [1, 2], firstBlocks: 3);

        cache.Release(0, keepBlocks: 2);

        Assert.True(cache.Contains(1) && cache.Contains(2));
        Assert.Equal((6, 0, 2), cache.Blocks);
    }

    [Fact]
    public void An_early_release_returns_a_private_copy_of_a_key_another_request_cached()
    {
        var cache = Lru(8);
        cache.TryStart(0, [1, 2], firstBlocks: 1);
        cache.TryAdmit(1, [1, 2], 0);
        Assert.True(cache.TryGrow(0, 1));

        // Request 0's block for key 2 is a private copy; forgetting it leaves request 1's cached block alone.
        cache.Release(0, keepBlocks: 1);

        Assert.True(cache.Contains(2));
        Assert.Equal((6, 2, 0), cache.Blocks);
    }

    [Fact]
    public void Arc_forgets_a_key_whose_block_was_never_fully_computed()
    {
        var arc = new ArcPolicy(4);
        var cache = new PrefixCache(4, 4, arc);
        cache.TryStart(0, [1, 2, 3], firstBlocks: 3);

        cache.Release(0, keepBlocks: 2);

        Assert.Equal([1UL, 2UL], arc.CachedKeys.Order());
        Assert.Equal((2, 0, 0, 0), arc.Sizes);
        // A later miss of key 3 is new to ARC (Case IV, into T1), not a repeat promoted to T2.
        cache.TryStart(1, [3], firstBlocks: 1);
        Assert.Equal((3, 0, 0, 0), arc.Sizes);
        Assert.Throws<InvalidOperationException>(() => arc.OnForgotten(9));
        Assert.Throws<InvalidOperationException>(() => arc.OnForgotten(1));
    }

    /// <summary>
    /// ARC tracks every cached key, held or kept. With requests ending early at random, ARC's cached keys must
    /// stay exactly the cache's: a forgotten key left behind in T1 or T2 would turn a later miss into a repeat.
    /// </summary>
    [Theory]
    [InlineData(1, 6, false)]
    [InlineData(1, 6, true)]
    [InlineData(2, 12, false)]
    [InlineData(2, 12, true)]
    [InlineData(3, 30, false)]
    [InlineData(3, 30, true)]
    public void Arc_tracks_the_same_keys_as_the_cache_when_requests_end_early(int seed, int capacity, bool byRelease)
    {
        var arc = new ArcPolicy(capacity, byRelease);
        var cache = new PrefixCache(capacity, 4, arc);
        var rng = new Random(seed + 100);
        var held = new Dictionary<long, (int Hits, int Blocks, IReadOnlyList<ulong> Keys)>();
        int forgotten = 0;

        foreach (var step in RandomSessions.Steps(seed, 4_000))
        {
            if (step.Release is { } done)
            {
                if (held.Remove(done, out var h))
                {
                    // Keep at least the hits; past them, forget only if no other running request shares the keys.
                    int fewest = h.Hits;
                    for (int i = h.Hits; i < h.Blocks && i < h.Keys.Count; i++)
                    {
                        if (held.Values.Any(o => o.Keys.Take(o.Blocks).Contains(h.Keys[i])))
                            fewest = i + 1;
                    }
                    int keep = rng.Next(fewest, h.Blocks + 1);
                    int before = cache.CachedBlocks;
                    cache.Release(done, keep);
                    forgotten += before - cache.CachedBlocks;
                }
                else
                {
                    cache.Release(done);
                }
            }
            else if (cache.TryStart(step.Request, step.Keys, rng.Next(0, 3)) is { } got)
            {
                step.Admitted();
                held[step.Request] = (got.HitBlocks, got.HitBlocks + got.MissBlocks + got.PrivateBlocks, step.Keys);
            }

            if (held.Count > 0)
            {
                long request = held.Keys.ElementAt(rng.Next(held.Count));
                int more = rng.Next(1, 4);
                if (cache.TryGrow(request, more))
                    held[request] = held[request] with { Blocks = held[request].Blocks + more };
            }

            Assert.Equal(cache.CachedBlocks, arc.CachedKeys.Count());
            Assert.All(step.Keys, k => Assert.Equal(cache.Contains(k), arc.CachedKeys.Contains(k)));
        }

        Assert.True(forgotten > 100, $"only {forgotten} keys forgotten");
        Assert.True(cache.Stats.Evictions > 100, $"only {cache.Stats.Evictions} evictions");
    }

    [Fact]
    public void Keeping_every_block_is_a_plain_release()
    {
        var plain = Lru(8);
        var early = Lru(8);
        foreach (var cache in new[] { plain, early })
        {
            cache.TryAdmit(9, [1], 0);
            cache.Release(9);
            cache.TryStart(0, [1, 2, 3], firstBlocks: 3);
        }

        plain.Release(0);
        early.Release(0, keepBlocks: 4);

        Assert.Equal(plain.Blocks, early.Blocks);
        Assert.Equal(plain.CachedBlocks, early.CachedBlocks);
        Assert.Equal(new Admission(3, 0, 0), early.TryStart(1, [1, 2, 3], firstBlocks: 0));
    }

    [Fact]
    public void An_early_release_that_would_forget_a_shared_or_reused_block_throws_and_changes_nothing()
    {
        var cache = Lru(8);
        cache.TryAdmit(9, [1], 0);
        cache.Release(9);
        cache.TryStart(0, [1, 2, 3], firstBlocks: 2);
        cache.TryAdmit(1, [1, 2], 0);
        var before = (cache.Blocks, cache.CachedBlocks);

        // Block 0 is a hit, block 1 (key 2) is shared with request 1: both were fully computed.
        Assert.Throws<ArgumentOutOfRangeException>(() => cache.Release(0, keepBlocks: 0));
        Assert.Throws<InvalidOperationException>(() => cache.Release(0, keepBlocks: 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => cache.Release(0, keepBlocks: 4));
        Assert.Throws<KeyNotFoundException>(() => cache.Release(7, keepBlocks: 0));

        Assert.Equal(before, (cache.Blocks, cache.CachedBlocks));
        cache.Release(0, keepBlocks: 2);
        Assert.True(cache.Contains(2));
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
    public void Misuse_throws()
    {
        var cache = Lru(4);
        cache.TryStart(0, [1], 1);

        Assert.Throws<InvalidOperationException>(() => cache.TryStart(0, [2], 1));
        Assert.Throws<ArgumentNullException>(() => cache.TryStart(1, null!, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => cache.TryStart(1, [2], -1));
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
    /// the plain reference cache. Every start, every grow and every eviction must match. With
    /// <paramref name="early"/>, every release ends the request early, keeping a random number of blocks from
    /// the fewest allowed to all of them.
    /// </summary>
    [Theory]
    [InlineData(1, 6, false)]
    [InlineData(2, 12, false)]
    [InlineData(3, 30, false)]
    [InlineData(1, 6, true)]
    [InlineData(2, 12, true)]
    [InlineData(3, 30, true)]
    public void Matches_the_reference_cache_when_requests_grow(int seed, int capacity, bool early)
    {
        var cache = Lru(capacity);
        var reference = new ReferenceCache(capacity, blockSize: 4);
        var rng = new Random(seed + 100);
        var cut = new Random(seed + 200);
        var running = new List<long>();
        int grows = 0, failedGrows = 0, forgotten = 0;

        foreach (var step in RandomSessions.Steps(seed, 4_000))
        {
            if (step.Release is { } done)
            {
                if (early && running.Contains(done))
                {
                    int keep = cut.Next(reference.FewestToKeep(done), reference.BlocksOf(done) + 1);
                    int cachedBefore = reference.CachedCount;
                    cache.Release(done, keep);
                    reference.Release(done, keep);
                    forgotten += cachedBefore - reference.CachedCount;
                }
                else
                {
                    cache.Release(done);
                    reference.Release(done);
                }
                running.Remove(done);
            }
            else
            {
                int first = rng.Next(0, 3);
                var got = cache.TryStart(step.Request, step.Keys, first);
                var expected = reference.TryStart(step.Request, step.Keys, first);
                Assert.Equal(expected is null, got is null);
                if (got is { } g && expected is { } e)
                {
                    Assert.Equal((e.Hits, e.Misses, e.Private), (g.HitBlocks, g.MissBlocks, g.PrivateBlocks));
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
        Assert.True(failedGrows > 10 && grows - failedGrows > 1_000, $"{grows} grows, {failedGrows} failed");
        if (early)
            Assert.True(forgotten > 100, $"only {forgotten} keys forgotten");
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
        public void OnForgotten(ulong key) { Calls++; Log.Add($"forgotten {key}"); }
        public bool TryEvict(out int block, out ulong key)
        {
            Calls++;
            bool ok = _inner.TryEvict(out block, out key);
            Log.Add($"evict {key}");
            return ok;
        }
    }
}
