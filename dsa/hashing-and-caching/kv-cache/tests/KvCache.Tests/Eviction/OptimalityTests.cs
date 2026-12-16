using KvCache.Eviction;

namespace KvCache.Tests.Eviction;

/// <summary>
/// Belady, LRU and ARC against the brute-force best (BestPossible) on small workloads, where every combination of
/// eviction choices can be tried.
/// </summary>
public class OptimalityTests
{
    private const int BlockSize = 4;

    private static IReadOnlyList<ulong> Stream(IEnumerable<Replay.Request> workload) =>
        workload.SelectMany(r => r.Keys).ToList();

    /// <summary>
    /// Worked by hand. Capacity 2, one-block requests 1 2 3 1 2 3. Three first-time misses can't be avoided, and
    /// with room for two of three keys at most two of the last three can hit. Belady gets both: at the second 2
    /// it drops 1, which is never used again. LRU always drops the key needed next and gets none.
    /// </summary>
    [Fact]
    public void A_cycle_one_longer_than_the_cache()
    {
        var workload = new ulong[] { 1, 2, 3, 1, 2, 3 }.Select(k => new Replay.Request([k], 0)).ToList();

        Assert.Equal(2, BestPossible.Search(2, BlockSize, workload).Hits);
        Assert.Equal(2, Replay.Hits(2, BlockSize, workload, new BeladyPolicy(Stream(workload))));
        Assert.Equal(0, Replay.Hits(2, BlockSize, workload, new LruPolicy()));
    }

    /// <summary>
    /// Worked by hand, capacity 3: requests [1 5 3], [2 1 5], [1], keys not chained (1 follows 2 in the second
    /// request, though it started the first). The second request misses at 2, so 1 and 5 sit behind a miss: their
    /// cached copies can't be used, and the request's own blocks for them stay private while those copies are
    /// cached. It needs all 3 blocks, so all three old blocks go, one at a time.
    /// Belady drops 3 and 5 first (never used again) and keeps 1 (used next) until the end, so the request's block
    /// for 1 stays private and the third request misses. ARC drops 1 first, so the request's block for 1 is cached
    /// and the third request hits. Belady judges a key by when it is requested next, but on a prefix cache a key
    /// behind a miss can't hit. With chained keys a key always follows the same parent, so this can't happen.
    /// </summary>
    [Fact]
    public void With_unchained_keys_ARC_can_beat_Belady()
    {
        var workload = new[] { new ulong[] { 1, 5, 3 }, [2, 1, 5], [1] }.Select(k => new Replay.Request(k, 0)).ToList();

        Assert.Equal(0, Replay.Hits(3, BlockSize, workload, new BeladyPolicy(Stream(workload))));
        Assert.Equal(1, Replay.Hits(3, BlockSize, workload, new ArcPolicy(3)));
        Assert.Equal(1, BestPossible.Search(3, BlockSize, workload).Hits);
    }

    /// <summary>
    /// One key per request and nothing shared is a plain page cache, where Belady's rule is the classic optimum.
    /// The expected count also comes from PlainBelady, a few lines on a list that don't go through PrefixCache,
    /// so a hit-counting bug in the cache would show here.
    /// </summary>
    [Fact]
    public void On_plain_pages_Belady_is_the_best_possible()
    {
        for (int seed = 0; seed < 150; seed++)
        {
            var rng = new Random(seed);
            int capacity = 2 + rng.Next(3);
            var workload = Enumerable.Range(0, 9 + rng.Next(3))
                .Select(_ => new Replay.Request([(ulong)rng.Next(2 * capacity)], 0))
                .ToList();

            var (best, _) = BestPossible.Search(capacity, BlockSize, workload);
            var belady = new BeladyPolicy(Stream(workload));
            Assert.Equal(PlainBelady(capacity, Stream(workload)), best);
            Assert.Equal(best, Replay.Hits(capacity, BlockSize, workload, belady));
            Assert.True(belady.Finished);
        }
    }

    // Belady on a plain list of pages: on a miss with the cache full, drop the page used again furthest away.
    private static int PlainBelady(int capacity, IReadOnlyList<ulong> pages)
    {
        var cache = new List<ulong>();
        int hits = 0;
        for (int t = 0; t < pages.Count; t++)
        {
            if (cache.Contains(pages[t]))
            {
                hits++;
                continue;
            }
            if (cache.Count == capacity)
            {
                int NextUse(ulong page)
                {
                    for (int u = t + 1; u < pages.Count; u++)
                        if (pages[u] == page)
                            return u;
                    return int.MaxValue;
                }
                cache.Remove(cache.MaxBy(NextUse));
            }
            cache.Add(pages[t]);
        }
        return hits;
    }

    /// <summary>
    /// Prefix workloads: requests are paths down a small binary tree of chained keys (conversations that branch),
    /// some with a private block, with 1 to 3 requests in flight. No policy can beat the brute-force best. Belady
    /// matched it on every one of these workloads. A likely reason: a key's parent is in every request that uses
    /// the key, just before it, so while the child will be used again the parent's next use is sooner, and Belady
    /// won't drop the parent and keep the child. (When neither is used again the order doesn't matter.) That is an
    /// observation on these cases, not a proof. LRU and ARC fall short on some (on this seed set: 135 workloads
    /// have a real choice to make, LRU falls short on 15, ARC on 47), so the search has something to find.
    /// </summary>
    [Fact]
    public void On_prefix_workloads_no_policy_beats_the_best_and_Belady_matches_it()
    {
        int lruShort = 0, arcShort = 0, realChoices = 0;

        for (int seed = 0; seed < 300; seed++)
        {
            var rng = new Random(seed);
            int window = 1 + rng.Next(3);
            int capacity = 3 * window + rng.Next(2);
            var workload = new List<Replay.Request>();
            for (int i = 5 + rng.Next(3); i > 0; i--)
            {
                int privateBlocks = rng.Next(3) == 0 ? 1 : 0;
                var path = new List<ulong>();
                ulong node = 1;
                for (int depth = 1 + rng.Next(3 - privateBlocks); depth > 0; depth--)
                    path.Add(node = node * 2 + (ulong)rng.Next(2));
                workload.Add(new Replay.Request([.. path], privateBlocks * BlockSize));
            }

            var (best, runs) = BestPossible.Search(capacity, BlockSize, workload, window);
            var beladyPolicy = new BeladyPolicy(Stream(workload));
            long belady = Replay.Hits(capacity, BlockSize, workload, beladyPolicy, window);
            Assert.True(beladyPolicy.Finished);
            long lru = Replay.Hits(capacity, BlockSize, workload, new LruPolicy(), window);
            long arc = Replay.Hits(capacity, BlockSize, workload, new ArcPolicy(capacity), window);

            Assert.Equal(best, belady);
            Assert.True(lru <= best && arc <= best, $"seed {seed}: LRU {lru}, ARC {arc}, best {best}");
            lruShort += lru < best ? 1 : 0;
            arcShort += arc < best ? 1 : 0;
            realChoices += runs > 1 ? 1 : 0;
        }

        Assert.True(realChoices > 100, $"only {realChoices} workloads had a real choice to make");
        Assert.True(lruShort > 5, $"LRU fell short on only {lruShort}");
        Assert.True(arcShort > 20, $"ARC fell short on only {arcShort}");
    }
}
