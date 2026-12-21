using KvCache.Blocks;
using KvCache.Eviction;
using KvCache.Tiers;
using KvCache.Traces;

namespace KvCache.Tests.Traces;

public class TraceReplayTests
{
    private const int BlockSize = 4;

    private static TraceRequest Req(int privateTokens, params ulong[] keys) => new(0, keys, privateTokens, keys.Length * BlockSize, privateTokens);

    // Passes every call to a real PrefixCache and writes down admissions and releases in order.
    private sealed class Logged(int capacity, IEvictionPolicy policy) : IBlockManager
    {
        private readonly PrefixCache _inner = new(capacity, TraceReplayTests.BlockSize, policy);
        public List<string> Log { get; } = [];
        public int Capacity => _inner.Capacity;
        public int BlockSize => _inner.BlockSize;
        public CacheStats Stats => _inner.Stats;
        public (int Empty, int Held, int Kept) Blocks => _inner.Blocks;

        public Admission? TryAdmit(long request, IReadOnlyList<ulong> fullBlockKeys, int privateTokens)
        {
            var got = _inner.TryAdmit(request, fullBlockKeys, privateTokens);
            Log.Add(got is null ? $"refused {request}" : $"admit {request}");
            return got;
        }

        public void Release(long request)
        {
            Log.Add($"release {request}");
            _inner.Release(request);
        }
    }

    [Fact]
    public void Blocks_needed_counts_full_blocks_and_rounds_private_tokens_up()
    {
        Assert.Equal(2 + 2, TraceReplay.BlocksNeeded(Req(5, 1, 2), BlockSize));
        Assert.Equal(1, TraceReplay.BlocksNeeded(Req(0, 1), BlockSize));
        Assert.Equal(1, TraceReplay.BlocksNeeded(Req(4), BlockSize));
    }

    [Fact]
    public void With_window_one_each_request_ends_before_the_next_starts()
    {
        var cache = new Logged(8, new LruPolicy());

        var counts = TraceReplay.Run(cache, [Req(0, 1, 2), Req(0, 1, 2, 3)], window: 1);

        Assert.Equal(["admit 0", "release 0", "admit 1", "release 1"], cache.Log);
        Assert.Equal(new ReplayCounts(Admitted: 2, Skipped: 0, EarlyReleases: 0), counts);
        Assert.Equal(2, cache.Stats.HitBlocks);
    }

    [Fact]
    public void The_window_caps_requests_in_flight_and_the_oldest_ends_first()
    {
        var cache = new Logged(10, new LruPolicy());

        TraceReplay.Run(cache, [Req(0, 1), Req(0, 2), Req(0, 3)], window: 2);

        Assert.Equal(["admit 0", "admit 1", "release 0", "admit 2", "release 1", "release 2"], cache.Log);
    }

    [Fact]
    public void When_memory_is_short_the_oldest_request_ends_early()
    {
        // Each request needs 2 blocks and the GPU has 4: the third can't start while two are in flight, even though
        // the window allows three.
        var cache = new Logged(4, new LruPolicy());

        var counts = TraceReplay.Run(cache, [Req(0, 1, 2), Req(0, 3, 4), Req(0, 5, 6)], window: 3);

        Assert.Equal(["admit 0", "admit 1", "release 0", "admit 2", "release 1", "release 2"], cache.Log);
        Assert.Equal(new ReplayCounts(Admitted: 3, Skipped: 0, EarlyReleases: 1), counts);
    }

    [Fact]
    public void A_full_window_ends_the_oldest_before_memory_is_checked()
    {
        // Window 2 and 4 blocks: the third request finds the window full, so request 0 ends as a normal release.
        // After that, 2 + 2 blocks fit, so nothing ends early.
        var cache = new Logged(4, new LruPolicy());

        var counts = TraceReplay.Run(cache, [Req(0, 1, 2), Req(0, 3, 4), Req(0, 5, 6)], window: 2);

        Assert.Equal(["admit 0", "admit 1", "release 0", "admit 2", "release 1", "release 2"], cache.Log);
        Assert.Equal(0, counts.EarlyReleases);
    }

    [Fact]
    public void Shared_blocks_get_no_credit_when_deciding_who_ends_early()
    {
        // Request 1 shares both blocks of request 0, so the cache could hold both at once (3 blocks). The rule
        // counts 2 + 3 = 5 > 4 and ends request 0 first. That keeps the order the same for every policy.
        var cache = new Logged(4, new LruPolicy());

        var counts = TraceReplay.Run(cache, [Req(0, 1, 2), Req(0, 1, 2, 3)], window: 2);

        Assert.Equal(["admit 0", "release 0", "admit 1", "release 1"], cache.Log);
        Assert.Equal(1, counts.EarlyReleases);
    }

    [Fact]
    public void A_request_bigger_than_the_whole_gpu_is_skipped()
    {
        var cache = new Logged(3, new LruPolicy());
        var requests = new[] { Req(0, 1), Req(0, 2, 3, 4, 5), Req(0, 1, 6) };

        var counts = TraceReplay.Run(cache, requests, window: 1);

        Assert.Equal(["admit 0", "release 0", "admit 2", "release 2"], cache.Log);
        Assert.Equal(new ReplayCounts(Admitted: 2, Skipped: 1, EarlyReleases: 0), counts);
        Assert.Equal([0, 2], TraceReplay.Fitting(requests, capacity: 3, BlockSize).Select(r => Array.IndexOf(requests, r)));
    }

    [Fact]
    public void Private_tokens_count_toward_fitting()
    {
        // 1 key + 9 private tokens (3 blocks) = 4 blocks, on a GPU of 3.
        var cache = new Logged(3, new LruPolicy());

        var counts = TraceReplay.Run(cache, [Req(9, 1)], window: 1);

        Assert.Equal(new ReplayCounts(Admitted: 0, Skipped: 1, EarlyReleases: 0), counts);
        Assert.Empty(cache.Log);
    }

    [Fact]
    public void Every_request_is_released_at_the_end()
    {
        var cache = new Logged(12, new LruPolicy());

        TraceReplay.Run(cache, [Req(3, 1), Req(0, 2), Req(5, 1, 3)], window: 8);

        Assert.Equal((12, 0), (cache.Blocks.Empty + cache.Blocks.Kept, cache.Blocks.Held));
        Assert.Equal(3, cache.Log.Count(l => l.StartsWith("release")));
    }

    [Fact]
    public void Broken_calls_throw()
    {
        var cache = new Logged(4, new LruPolicy());

        Assert.Throws<ArgumentOutOfRangeException>(() => TraceReplay.Run(cache, [], window: 0));
        Assert.Throws<ArgumentNullException>(() => TraceReplay.Run(null!, [], window: 1));
        Assert.Throws<ArgumentNullException>(() => TraceReplay.Run(cache, null!, window: 1));
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(2, 3)]
    [InlineData(3, 8)]
    public void The_order_is_the_same_for_every_policy_and_nothing_is_refused(int seed, int window)
    {
        var requests = TreeWorkload(seed, count: 400);
        int capacity = 12;
        var stream = TraceReplay.Fitting(requests, capacity, BlockSize).SelectMany(r => r.FullBlockKeys).ToList();
        var belady = new BeladyPolicy(stream);
        var logs = new List<List<string>>();

        foreach (IEvictionPolicy policy in new IEvictionPolicy[] { new LruPolicy(), new ArcPolicy(capacity), belady })
        {
            var cache = new Logged(capacity, policy);
            var counts = TraceReplay.Run(cache, requests, window);
            Assert.DoesNotContain(cache.Log, l => l.StartsWith("refused"));
            Assert.True(counts.EarlyReleases > 0 || window == 1, "memory never ran short; the test needs a smaller GPU");
            Assert.True(counts.Skipped > 0, "nothing was skipped; the test needs a bigger request");
            logs.Add(cache.Log);
        }

        Assert.Equal(logs[0], logs[1]);
        Assert.Equal(logs[0], logs[2]);
        Assert.True(belady.Finished);
    }

    [Theory]
    [InlineData(1, 1, 10)]
    [InlineData(2, 4, 10)]
    [InlineData(3, 8, 16)]
    [InlineData(4, 2, 30)]
    public void No_policy_beats_Belady_and_Belady_does_not_beat_the_ceiling(int seed, int window, int capacity)
    {
        var requests = TreeWorkload(seed, count: 400);
        var fitting = TraceReplay.Fitting(requests, capacity, BlockSize);
        long ceiling = PrefixBound.Hits(fitting);

        long Hits(IBlockManager m)
        {
            TraceReplay.Run(m, requests, window);
            return m.Stats.HitBlocks;
        }

        var beladyPolicy = new BeladyPolicy(fitting.SelectMany(r => r.FullBlockKeys).ToList());
        long belady = Hits(new PrefixCache(capacity, BlockSize, beladyPolicy));
        Assert.True(beladyPolicy.Finished);
        long lru = Hits(new PrefixCache(capacity, BlockSize, new LruPolicy()));
        long arc = Hits(new PrefixCache(capacity, BlockSize, new ArcPolicy(capacity)));
        long tieredGpu = Hits(new TieredCache(capacity, BlockSize, new LruPolicy(), cpuCapacity: 4 * capacity));

        Assert.True(belady <= ceiling, $"Belady {belady} > ceiling {ceiling}");
        Assert.True(lru <= belady, $"LRU {lru} > Belady {belady}");
        Assert.True(arc <= belady, $"ARC {arc} > Belady {belady}");
        Assert.Equal(lru, tieredGpu);
        Assert.True(lru < ceiling, "the GPU never ran short; the test needs a smaller GPU");
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(2, 8)]
    public void With_room_for_all_every_policy_reaches_the_ceiling(int seed, int window)
    {
        var requests = TreeWorkload(seed, count: 400);
        int capacity = requests.Sum(r => TraceReplay.BlocksNeeded(r, BlockSize));
        long ceiling = PrefixBound.Hits(requests);

        var managers = new IBlockManager[]
        {
            new PrefixCache(capacity, BlockSize, new LruPolicy()),
            new PrefixCache(capacity, BlockSize, new ArcPolicy(capacity)),
            new SingleQueueCache(capacity, BlockSize),
            new TieredCache(capacity, BlockSize, new LruPolicy(), cpuCapacity: 8),
        };
        foreach (var cache in managers)
        {
            var counts = TraceReplay.Run(cache, requests, window);
            Assert.Equal(0, counts.Skipped);
            Assert.Equal(ceiling, cache.Stats.HitBlocks);
            Assert.Equal(0, cache.Stats.Evictions);
        }
    }

    /// <summary>
    /// Keys that aren't chained, with repeats inside a request and keys cached behind a miss: the edge cases behind
    /// "never refuses". Belady can be beaten when keys aren't chained (OptimalityTests.With_unchained_keys_ARC_can_beat_Belady),
    /// so only the ceiling and the schedule are checked.
    /// </summary>
    [Theory]
    [InlineData(1, 1, 6)]
    [InlineData(2, 3, 8)]
    [InlineData(3, 6, 12)]
    public void Unchained_keys_with_repeats_are_never_refused_and_stay_under_the_ceiling(int seed, int window, int capacity)
    {
        var rng = new Random(seed);
        var requests = Enumerable.Range(0, 600).Select(i =>
        {
            var keys = Enumerable.Range(0, 1 + rng.Next(5)).Select(_ => (ulong)rng.Next(12)).ToArray();
            int output = rng.Next(0, 9);
            return new TraceRequest(i, keys, output, keys.Length * BlockSize, output);
        }).ToList();
        var fitting = TraceReplay.Fitting(requests, capacity, BlockSize);
        long ceiling = PrefixBound.Hits(fitting);
        var belady = new BeladyPolicy(fitting.SelectMany(r => r.FullBlockKeys).ToList());

        var managers = new IBlockManager[]
        {
            new PrefixCache(capacity, BlockSize, new LruPolicy()),
            new PrefixCache(capacity, BlockSize, new ArcPolicy(capacity)),
            new PrefixCache(capacity, BlockSize, belady),
            new SingleQueueCache(capacity, BlockSize),
            new TieredCache(capacity, BlockSize, new LruPolicy(), cpuCapacity: 2 * capacity),
        };
        foreach (var cache in managers)
        {
            TraceReplay.Run(cache, requests, window);
            Assert.Equal(0, cache.Stats.Refused);
            Assert.True(cache.Stats.HitBlocks <= ceiling, $"{cache.GetType().Name}: {cache.Stats.HitBlocks} > {ceiling}");
            if (cache is TieredCache tiered)
                Assert.True(tiered.Stats.HitBlocks + tiered.Tiers.LoadedFromCpu + tiered.Tiers.LoadedFromDisk <= ceiling);
        }
        Assert.True(belady.Finished);
        Assert.True(requests.Any(r => r.FullBlockKeys.Distinct().Count() < r.FullBlockKeys.Count), "no repeated keys");
    }

    [Fact]
    public void Fitting_can_take_its_sizes_from_the_manager()
    {
        var requests = new[] { Req(0, 1), Req(0, 1, 2, 3, 4) };

        Assert.Single(TraceReplay.Fitting(requests, new PrefixCache(3, BlockSize, new LruPolicy())));
        Assert.Throws<ArgumentOutOfRangeException>(() => TraceReplay.BlocksNeeded(Req(-1, 1), BlockSize));
    }

    // Requests are paths down a tree of chained keys (branching 3, depth 1 to 6), like conversations that share a
    // system prompt and then go their own way. One in 50 is too big for a GPU of 12 blocks.
    internal static List<TraceRequest> TreeWorkload(int seed, int count)
    {
        var rng = new Random(seed);
        var ids = new Dictionary<(ulong Parent, int Child), ulong>();
        var requests = new List<TraceRequest>();
        for (int i = 0; i < count; i++)
        {
            int depth = rng.Next(50) == 0 ? 14 : 1 + rng.Next(6);
            var keys = new ulong[depth];
            ulong parent = 0;
            for (int d = 0; d < depth; d++)
            {
                var edge = (parent, rng.Next(3));
                if (!ids.TryGetValue(edge, out ulong id))
                    ids[edge] = id = (ulong)ids.Count + 1;
                keys[d] = parent = id;
            }
            int output = rng.Next(0, 9);
            requests.Add(new TraceRequest(i, keys, output, depth * BlockSize, output));
        }
        return requests;
    }
}
