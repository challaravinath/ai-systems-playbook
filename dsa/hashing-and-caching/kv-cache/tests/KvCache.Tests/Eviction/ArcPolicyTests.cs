using KvCache.Blocks;
using KvCache.Eviction;
using KvCache.Tests.Blocks;

namespace KvCache.Tests.Eviction;

public class ArcPolicyTests
{
    [Fact]
    public void A_forgotten_key_leaves_with_no_ghost_and_a_later_miss_of_it_is_new()
    {
        var arc = new ArcPolicy(capacity: 4);
        arc.OnAccess(1, hit: false);
        arc.OnAccess(2, hit: false);

        // Key 2 is still waiting for its block; it joins T1 and is dropped.
        arc.OnForgotten(2);

        Assert.Equal([1UL], arc.CachedKeys);
        Assert.Equal((1, 0, 0, 0), arc.Sizes);
        Assert.Equal(0, arc.Target);

        // Case IV, into T1. Left behind, key 2 would have been a Case I repeat, into T2.
        arc.OnAccess(2, hit: false);
        Assert.Equal((2, 0, 0, 0), arc.Sizes);
    }

    [Fact]
    public void A_forgotten_key_bound_for_T2_leaves_too_and_p_stays()
    {
        // The hand-worked trace up to 4 leaves key 3 in B1. A miss on it is Case II: p goes up, 3 heads for T2.
        var arc = new ArcPolicy(capacity: 2);
        var pages = new PageCache(2, arc);
        foreach (ulong key in new ulong[] { 1, 2, 3, 2, 4 })
            pages.Access(key);
        arc.OnAccess(3, hit: false);
        Assert.Equal((1, 2, 0, 0), arc.Sizes);
        Assert.Equal(1, arc.Target);

        arc.OnForgotten(3);

        Assert.DoesNotContain(3UL, arc.CachedKeys);
        Assert.Equal((1, 1, 0, 0), arc.Sizes);
        Assert.Equal(1, arc.Target);
    }

    [Fact]
    public void Only_a_cached_key_in_use_can_be_forgotten()
    {
        var arc = new ArcPolicy(capacity: 2);
        arc.OnAccess(1, hit: false);
        arc.OnKept(block: 0, key: 1);
        arc.OnAccess(2, hit: false);
        arc.OnKept(block: 1, key: 2);
        arc.OnAccess(3, hit: false);
        Assert.True(arc.TryEvict(out _, out ulong ghost));

        Assert.Throws<InvalidOperationException>(() => arc.OnForgotten(9));
        Assert.Throws<InvalidOperationException>(() => arc.OnForgotten(2));
        Assert.Throws<InvalidOperationException>(() => arc.OnForgotten(ghost));

        // A real ghost: the hand-worked trace up to 4 leaves key 3 in B1.
        var traced = new ArcPolicy(capacity: 2);
        var pages = new PageCache(2, traced);
        foreach (ulong key in new ulong[] { 1, 2, 3, 2, 4 })
            pages.Access(key);
        Assert.Equal(1, traced.Sizes.B1);
        Assert.Throws<InvalidOperationException>(() => traced.OnForgotten(3));
        IEvictionPolicy lru = new LruPolicy();
        lru.OnForgotten(9);
    }

    /// <summary>
    /// Worked by hand from Figure 4 with c = 2, accesses 1 2 3 2 4 3 2.
    /// 3 finds T1 = [1, 2] full and B1 empty (Case IV A), so 1 is evicted with no ghost.
    /// 2 moves to T2. 4 evicts 3 from T1 into B1 (|T1| = 1 > p = 0).
    /// 3 is found in B1, so p goes up by 1 and, with |T1| = 1 not above p, 2 is evicted from T2 into B2.
    /// 2 is found in B2, so p goes back down to 0 and 4 is evicted from T1.
    /// </summary>
    [Fact]
    public void Hand_worked_trace_with_both_adaptations()
    {
        var arc = new ArcPolicy(capacity: 2);
        var pages = new PageCache(2, arc);
        var evicted = new List<ulong?>();
        var targets = new List<double>();

        foreach (ulong key in new ulong[] { 1, 2, 3, 2, 4, 3, 2 })
        {
            evicted.Add(pages.Access(key));
            targets.Add(arc.Target);
        }

        Assert.Equal([null, null, 1UL, null, 3UL, 2UL, 4UL], evicted);
        Assert.Equal([0, 0, 0, 0, 0, 1, 0], targets);
        Assert.Equal((0, 2, 1, 0), arc.Sizes);
    }

    /// <summary>
    /// The answer key. With nothing in use, ArcPolicy must make exactly Figure 4's choices: the same page evicted
    /// at every access, the same p, the same list sizes. The stream mixes a hot set, cold keys and one-time scans
    /// so that both ghost lists get hit.
    /// </summary>
    [Theory]
    [InlineData(1, 1)]
    [InlineData(2, 2)]
    [InlineData(3, 3)]
    [InlineData(4, 5)]
    [InlineData(5, 8)]
    [InlineData(6, 16)]
    public void Matches_Figure_4_step_by_step(int seed, int capacity)
    {
        var arc = new ArcPolicy(capacity);
        var pages = new PageCache(capacity, arc);
        var reference = new ReferenceArc(capacity);
        var rng = new Random(seed);
        ulong nextScanKey = 1_000_000;
        int fromB1 = 0, fromB2 = 0;

        for (int i = 0; i < 5_000; i++)
        {
            ulong key = rng.Next(10) switch
            {
                < 5 => (ulong)rng.Next(capacity / 2 + 1),
                < 8 => (ulong)rng.Next(4 * capacity),
                _ => nextScanKey++,
            };

            double before = arc.Target;
            ulong? evicted = pages.Access(key);
            Assert.Equal(reference.Request(key), evicted);
            if (evicted is { } gone)
                Assert.False(pages.Contains(gone));
            fromB1 += arc.Target > before ? 1 : 0;
            fromB2 += arc.Target < before ? 1 : 0;
            Assert.Equal(reference.P, arc.Target);
            Assert.Equal(reference.Sizes, arc.Sizes);
        }

        if (capacity > 1)
        {
            Assert.True(fromB1 > 20, $"p went up only {fromB1} times");
            Assert.True(fromB2 > 20, $"p went down only {fromB2} times");
        }
    }

    /// <summary>
    /// The paper: "The policy ARC is scan-resistant". Two keys used twice sit in T2; a scan of 20 keys seen once
    /// only cycles through T1, so both keys are still cached afterwards. LRU loses them.
    /// </summary>
    [Fact]
    public void A_one_time_scan_does_not_flush_keys_used_twice()
    {
        var arc = new PageCache(4, new ArcPolicy(4));
        var lru = new PageCache(4, new LruPolicy());

        foreach (var cache in new[] { arc, lru })
        {
            foreach (ulong key in new ulong[] { 1, 2, 1, 2 })
                cache.Access(key);
            for (ulong scan = 100; scan < 120; scan++)
                cache.Access(scan);
        }

        Assert.True(arc.Contains(1) && arc.Contains(2));
        Assert.False(lru.Contains(1) || lru.Contains(2));
    }

    /// <summary>Our change: REPLACE picks T1, but T1's least recent block is in use, so the next one in T1 goes.</summary>
    [Fact]
    public void A_block_in_use_is_skipped_within_the_chosen_list()
    {
        var arc = new ArcPolicy(capacity: 3);
        arc.OnAccess(10, hit: false);
        arc.OnAccess(20, hit: false);
        arc.OnAccess(30, hit: false);
        arc.OnKept(block: 1, key: 20);
        arc.OnKept(block: 2, key: 30);

        Assert.True(arc.TryEvict(out int block, out ulong key));

        Assert.Equal((1, 20UL), (block, key));
        Assert.Equal((2, 0, 1, 0), arc.Sizes);
    }

    /// <summary>Our change: REPLACE picks T1, but every block in T1 is in use, so T2's least recent kept block goes.</summary>
    [Fact]
    public void When_the_chosen_list_has_nothing_kept_the_other_list_gives_one()
    {
        var arc = new ArcPolicy(capacity: 3);
        arc.OnAccess(10, hit: false);
        arc.OnKept(block: 0, key: 10);
        arc.OnAccess(10, hit: true);
        arc.OnAccess(20, hit: false);
        arc.OnAccess(30, hit: false);

        Assert.Equal(0, arc.Target);
        Assert.Equal((2, 1, 0, 0), arc.Sizes);
        Assert.True(arc.TryEvict(out int block, out ulong key));

        Assert.Equal((0, 10UL), (block, key));
        Assert.Equal((2, 0, 0, 1), arc.Sizes);
    }

    /// <summary>
    /// A miss that gets an empty block, then a private block of the same request that must evict. The missed key
    /// is still waiting to join T1, so the eviction counts |T1| without it (documented in the class comment) and
    /// the key joins right after.
    /// </summary>
    [Fact]
    public void A_private_block_can_evict_while_the_missed_key_waits()
    {
        var arc = new ArcPolicy(capacity: 3);
        var cache = new PrefixCache(3, blockSize: 4, arc);
        cache.TryAdmit(1, [10, 11], 0);
        cache.Release(1);                          // T1 = [10, 11], both kept, one empty block

        Assert.NotNull(cache.TryAdmit(2, [20], privateTokens: 4));   // 20 takes the empty block, the private block evicts

        Assert.Equal(1, cache.Stats.Evictions);
        Assert.False(cache.Contains(10));          // T1's least recent; |T1| = 2 > p = 0
        Assert.Equal((2, 0, 1, 0), arc.Sizes);     // T1 = [11, 20], B1 = [10]
        Assert.Equal([11UL, 20UL], arc.CachedKeys.Order());
    }

    [Fact]
    public void Nothing_kept_means_nothing_to_evict()
    {
        var arc = new ArcPolicy(capacity: 2);
        arc.OnAccess(10, hit: false);

        Assert.False(arc.TryEvict(out int block, out _));
        Assert.Equal(-1, block);
        Assert.Equal(0, arc.Count);
    }

    [Theory]
    [InlineData(false, 0)]
    [InlineData(true, 3)]
    public void By_release_order_a_request_loses_its_last_block_first(bool byRelease, int stillFound)
    {
        // Request A's prompt fills the cache and A finishes. B needs one block.
        var cache = new PrefixCache(capacity: 4, blockSize: 4, new ArcPolicy(4, byRelease));
        ulong[] a = [1, 2, 3, 4];
        Assert.NotNull(cache.TryAdmit(1, a, privateTokens: 0));
        cache.Release(1);
        Assert.NotNull(cache.TryAdmit(2, [9], privateTokens: 0));

        // The paper's order gives up block 1, read first, and nothing after it can be found. By release it is block 4.
        Assert.Equal(stillFound, cache.Lookup(a).OnGpu);
        Assert.Equal(3, a.Count(cache.Contains));
    }

    [Theory]
    [InlineData(false, 0)]
    [InlineData(true, 3)]
    public void By_release_order_holds_for_blocks_used_twice(bool byRelease, int stillFound)
    {
        var cache = new PrefixCache(capacity: 4, blockSize: 4, new ArcPolicy(4, byRelease));
        ulong[] a = [1, 2, 3, 4];
        for (int request = 1; request <= 2; request++)
        {
            Assert.NotNull(cache.TryAdmit(request, a, privateTokens: 0));
            cache.Release(request);
        }

        // All four are in T2 now, and T1 is empty, so the block for 9 comes from T2.
        Assert.NotNull(cache.TryAdmit(3, [9], privateTokens: 0));

        Assert.Equal(stillFound, cache.Lookup(a).OnGpu);
    }

    [Fact]
    public void By_release_order_a_start_in_T2_can_still_go_before_its_end_in_T1()
    {
        // The order holds within a list, not across them. 3 was used twice (T2), the 31 after it once (T1).
        var cache = new PrefixCache(capacity: 3, blockSize: 4, new ArcPolicy(3, byRelease: true));
        ulong[][] prompts = [[1, 11, 111], [3], [3, 31, 311], [1, 11]];
        for (int i = 0; i < prompts.Length; i++)
        {
            Assert.NotNull(cache.TryAdmit(i, prompts[i], privateTokens: 0));
            cache.Release(i);
        }

        Assert.False(cache.Contains(3));
        Assert.True(cache.Contains(31));
    }

    [Fact]
    public void By_release_order_a_key_stays_in_its_list()
    {
        var arc = new ArcPolicy(capacity: 4, byRelease: true);
        arc.OnAccess(1, hit: false);
        arc.OnAccess(2, hit: false);
        arc.OnAccess(2, hit: true);
        Assert.Equal((1, 1, 0, 0), arc.Sizes);

        arc.OnKept(block: 0, key: 1);
        arc.OnKept(block: 1, key: 2);

        // Being released isn't a use: 1 is still seen once, 2 twice, and p hasn't moved.
        Assert.Equal((1, 1, 0, 0), arc.Sizes);
        Assert.Equal(0, arc.Target);
        Assert.True(arc.TryEvict(out _, out ulong first));
        Assert.Equal(1UL, first);
    }

    [Fact]
    public void Broken_calls_are_refused()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new ArcPolicy(0));

        var arc = new ArcPolicy(capacity: 2);
        Assert.Throws<InvalidOperationException>(() => arc.OnAccess(10, hit: true));
        Assert.Throws<InvalidOperationException>(() => arc.OnKept(0, key: 10));
        Assert.Throws<InvalidOperationException>(() => arc.OnReused(0));

        arc.OnAccess(10, hit: false);
        arc.OnKept(0, key: 10);
        Assert.Throws<InvalidOperationException>(() => arc.OnKept(0, key: 10));
        arc.OnAccess(20, hit: false);
        Assert.Throws<InvalidOperationException>(() => arc.OnKept(0, key: 20));
    }

    /// <summary>
    /// ARC under the block pool's real calls, with shared prefixes, blocks in use and private blocks. After every
    /// step the lists must agree with the cache, and the paper's bounds must hold.
    /// </summary>
    [Theory]
    [InlineData(1, 6, false)]
    [InlineData(2, 12, false)]
    [InlineData(3, 30, false)]
    [InlineData(1, 6, true)]
    [InlineData(2, 12, true)]
    [InlineData(3, 30, true)]
    public void Under_random_sessions_the_lists_agree_with_the_cache(int seed, int capacity, bool byRelease)
    {
        var arc = new ArcPolicy(capacity, byRelease);
        var cache = new PrefixCache(capacity, blockSize: 4, arc);
        double highest = 0, previous = 0;
        int downs = 0;

        foreach (var step in RandomSessions.Steps(seed, 4_000))
        {
            if (step.Release is { } done)
                cache.Release(done);
            else if (cache.TryAdmit(step.Request, step.Keys, step.PrivateTokens) is not null)
                step.Admitted();

            var (t1, t2, b1, b2) = arc.Sizes;
            Assert.Equal(cache.CachedBlocks, t1 + t2);
            Assert.All(arc.CachedKeys, k => Assert.True(cache.Contains(k), $"ARC has {k}, the cache doesn't"));
            Assert.Equal(cache.Blocks.Kept, arc.Count);
            Assert.True(t1 + b1 <= capacity, $"|T1| + |B1| = {t1 + b1}");
            Assert.True(t1 + t2 + b1 + b2 <= 2 * capacity, $"directory {t1 + t2 + b1 + b2}");
            Assert.InRange(arc.Target, 0, capacity);
            downs += arc.Target < previous ? 1 : 0;
            previous = arc.Target;
            highest = Math.Max(highest, arc.Target);
        }

        Assert.True(cache.Stats.HitBlocks > 500, $"only {cache.Stats.HitBlocks} hit blocks");
        Assert.True(cache.Stats.Evictions > 100, $"only {cache.Stats.Evictions} evictions");
        Assert.True(highest >= 1, "p never went up");
        Assert.True(downs > 0, "p never came down");
    }
}
