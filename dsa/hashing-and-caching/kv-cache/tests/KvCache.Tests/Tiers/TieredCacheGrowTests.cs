using KvCache.Blocks;
using KvCache.Eviction;
using KvCache.Tests.Blocks;
using KvCache.Tiers;

namespace KvCache.Tests.Tiers;

/// <summary>Looking up, starting and growing requests on the GPU with CPU and disk tiers below it.</summary>
public class TieredCacheGrowTests
{
    private static TieredCache Lru(int gpu, int cpu) => new(gpu, blockSize: 4, new LruPolicy(), cpu);

    // GPU of 2 holds kept keys 5 and 6; keys 1 and 2 were evicted to the CPU.
    private static TieredCache FiveSixOnGpuOneTwoOnCpu()
    {
        var cache = Lru(gpu: 2, cpu: 4);
        cache.TryAdmit(100, [1, 2], 0);
        cache.Release(100);
        cache.TryAdmit(101, [5, 6], 0);
        cache.Release(101);
        Assert.True(cache.OnCpu(1) && cache.OnCpu(2) && cache.OnGpu(5) && cache.OnGpu(6));
        return cache;
    }

    [Fact]
    public void Lookup_counts_gpu_hits_and_loadable_blocks_and_changes_nothing()
    {
        var cache = FiveSixOnGpuOneTwoOnCpu();
        var before = (cache.Stats, cache.Tiers, cache.CpuBlocks, cache.DiskBlocks);

        Assert.Equal(new PrefixLookup(2, 2), cache.Lookup([5, 6, 1, 2, 9]));
        Assert.Equal(new PrefixLookup(0, 2), cache.Lookup([1, 2, 3]));
        Assert.Equal(new PrefixLookup(0, 0), cache.Lookup([9, 1]));
        Assert.Equal(new PrefixLookup(0, 1), cache.Lookup([1, 1]));
        // Key 5 is on the GPU behind the first GPU miss, so it stops the lower-tier lookup too.
        Assert.Equal(new PrefixLookup(0, 1), cache.Lookup([1, 5, 2]));

        Assert.Equal(before, (cache.Stats, cache.Tiers, cache.CpuBlocks, cache.DiskBlocks));
    }

    [Fact]
    public void A_start_loads_only_the_blocks_it_takes_and_a_grown_key_is_computed()
    {
        var cache = FiveSixOnGpuOneTwoOnCpu();
        long computed = cache.Tiers.Recomputed;

        Assert.Equal(new Admission(0, 1, 0), cache.TryStart(0, [1, 2], firstBlocks: 1));

        Assert.Equal((1L, computed), (cache.Tiers.LoadedFromCpu, cache.Tiers.Recomputed));
        Assert.True(cache.OnGpu(1) && cache.OnCpu(2));
        Assert.True(cache.OnCpu(6), "the start's eviction moves down");

        Assert.True(cache.TryGrow(0, 1));

        Assert.Equal((1L, computed + 1, 1L), (cache.Tiers.LoadedFromCpu, cache.Tiers.Recomputed, cache.Tiers.CopiesDropped));
        Assert.True(cache.OnGpu(2) && !cache.OnCpu(2));
        Assert.True(cache.OnCpu(5), "the grow's eviction moves down");
        Assert.Equal(cache.Stats.MissBlocks, cache.Tiers.LoadedFromCpu + cache.Tiers.Recomputed);
    }

    [Fact]
    public void A_grow_reaching_a_key_on_disk_computes_it_and_drops_the_disk_copy()
    {
        var cache = Lru(gpu: 2, cpu: 0);
        cache.TryAdmit(100, [1, 2], 0);
        cache.Release(100);
        cache.TryAdmit(101, [5, 6], 0);
        cache.Release(101);
        Assert.True(cache.OnDisk(1) && cache.OnDisk(2));
        cache.TryStart(0, [1, 2], firstBlocks: 1);
        long computed = cache.Tiers.Recomputed;

        Assert.True(cache.TryGrow(0, 1));

        Assert.True(cache.OnGpu(2) && !cache.OnDisk(2));
        Assert.Equal((1L, computed + 1, 1L), (cache.Tiers.LoadedFromDisk, cache.Tiers.Recomputed, cache.Tiers.CopiesDropped));
    }

    [Fact]
    public void A_limit_stops_loads_and_the_cut_off_key_is_computed()
    {
        var cache = FiveSixOnGpuOneTwoOnCpu();
        long computed = cache.Tiers.Recomputed;

        Assert.Equal(new Admission(0, 2, 0), cache.TryStart(0, [1, 2], firstBlocks: 2, maxReused: 1));

        Assert.Equal((1L, computed + 1, 1L), (cache.Tiers.LoadedFromCpu, cache.Tiers.Recomputed, cache.Tiers.CopiesDropped));
        Assert.True(cache.OnGpu(2) && !cache.OnCpu(2));
    }

    [Fact]
    public void A_limit_below_the_gpu_hits_gives_the_cut_off_key_a_private_copy()
    {
        var cache = Lru(gpu: 4, cpu: 4);
        cache.TryAdmit(100, [5, 6], 0);
        cache.Release(100);

        Assert.Equal(new Admission(1, 1, 0), cache.TryStart(0, [5, 6], firstBlocks: 1, maxReused: 1));

        // Request 0 holds key 5's block and its own copy of key 6; the cached block for key 6 stays kept.
        Assert.Equal((1L, 3L), (cache.Stats.HitBlocks, cache.Stats.MissBlocks));
        Assert.Equal((0L, 0L), (cache.Tiers.LoadedFromCpu, cache.Tiers.LoadedFromDisk));
        Assert.True(cache.OnGpu(5) && cache.OnGpu(6));
        Assert.Equal(2, cache.AvailableBlocks);
    }

    [Fact]
    public void A_limit_at_or_above_what_is_found_changes_nothing()
    {
        // At the limit, with two loadable blocks and no GPU hits.
        var limited = FiveSixOnGpuOneTwoOnCpu();
        var plain = FiveSixOnGpuOneTwoOnCpu();
        var got = limited.TryStart(0, [1, 2, 3], firstBlocks: 2, maxReused: 2);
        Assert.NotNull(got);
        Assert.Equal(plain.TryStart(0, [1, 2, 3], firstBlocks: 2), got);
        Assert.Equal(2L, limited.Tiers.LoadedFromCpu);
        Assert.Equal((plain.Stats, plain.Tiers, plain.CpuBlocks), (limited.Stats, limited.Tiers, limited.CpuBlocks));

        // Above it, with two GPU hits.
        limited = Lru(gpu: 4, cpu: 4);
        plain = Lru(gpu: 4, cpu: 4);
        foreach (var cache in new[] { limited, plain })
        {
            cache.TryAdmit(100, [1, 2], 0);
            cache.Release(100);
        }
        got = limited.TryStart(0, [1, 2, 3], firstBlocks: 1, maxReused: 5);
        Assert.Equal(new Admission(2, 1, 0), got);
        Assert.Equal(plain.TryStart(0, [1, 2, 3], firstBlocks: 1), got);
        Assert.Equal((plain.Stats, plain.Tiers, plain.CpuBlocks), (limited.Stats, limited.Tiers, limited.CpuBlocks));
    }

    [Fact]
    public void A_negative_limit_throws_and_changes_nothing()
    {
        var cache = FiveSixOnGpuOneTwoOnCpu();
        var before = (cache.Stats, cache.Tiers, cache.CpuBlocks, cache.DiskBlocks);

        var thrown = Assert.Throws<ArgumentOutOfRangeException>(() => cache.TryStart(0, new List<ulong> { 1, 2 }, 1, maxReused: -1));

        Assert.Equal("maxReused", thrown.ParamName);
        Assert.Equal(before, (cache.Stats, cache.Tiers, cache.CpuBlocks, cache.DiskBlocks));
    }

    [Fact]
    public void A_refused_start_changes_no_tier()
    {
        var cache = FiveSixOnGpuOneTwoOnCpu();
        Assert.NotNull(cache.TryStart(0, [9, 8], firstBlocks: 2));
        var before = (cache.Stats.Admitted, cache.Tiers, cache.CpuBlocks, cache.DiskBlocks);

        Assert.Null(cache.TryStart(1, [1, 2], firstBlocks: 1));

        Assert.Equal(before, (cache.Stats.Admitted, cache.Tiers, cache.CpuBlocks, cache.DiskBlocks));
        Assert.True(cache.OnCpu(1) && cache.OnCpu(2));
    }

    [Fact]
    public void A_half_grown_request_leaves_its_untaken_copies_where_they_are()
    {
        var cache = FiveSixOnGpuOneTwoOnCpu();
        cache.TryStart(0, [1, 2], firstBlocks: 1);

        cache.Release(0);

        Assert.True(cache.OnCpu(2));
        Assert.Equal(new PrefixLookup(1, 1), cache.Lookup([1, 2]));
        Assert.NotNull(cache.TryStart(1, [1, 2], firstBlocks: 1));
        Assert.Equal(2L, cache.Tiers.LoadedFromCpu);
    }

    [Fact]
    public void A_request_started_again_under_the_same_id_forgets_its_first_run()
    {
        // A scheduler restarts a pre-empted request under its own id.
        var cache = Lru(gpu: 8, cpu: 4);
        cache.TryStart(0, [1, 2, 3], firstBlocks: 1);
        cache.Release(0);
        cache.TryStart(0, [7], firstBlocks: 1);
        long computed = cache.Tiers.Recomputed;
        long misses = cache.Stats.MissBlocks;

        Assert.True(cache.TryGrow(0, 1));

        Assert.Equal((computed, misses), (cache.Tiers.Recomputed, cache.Stats.MissBlocks));
        Assert.False(cache.OnGpu(2));
    }

    [Fact]
    public void A_grow_that_cannot_fit_changes_no_tier()
    {
        var cache = Lru(gpu: 2, cpu: 2);
        cache.TryStart(0, [1, 2, 3], firstBlocks: 2);
        var before = (cache.Stats, cache.Tiers, cache.CpuBlocks, cache.DiskBlocks, cache.AvailableBlocks);

        Assert.Equal(0, cache.AvailableBlocks);
        Assert.False(cache.TryGrow(0, 1));

        Assert.Equal(before, (cache.Stats, cache.Tiers, cache.CpuBlocks, cache.DiskBlocks, cache.AvailableBlocks));
        Assert.Throws<KeyNotFoundException>(() => cache.TryGrow(9, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => cache.TryGrow(0, -1));
    }

    /// <summary>Started with every block, a request must leave GPU and tiers exactly as an admission does.</summary>
    [Theory]
    [InlineData(1, 6, 6, false)]
    [InlineData(2, 10, 0, false)]
    [InlineData(1, 6, 6, true)]
    [InlineData(3, 16, 40, true)]
    public void Starting_with_every_block_is_admitting(int seed, int gpu, int cpu, bool arc)
    {
        TieredCache Make() => new(gpu, 4, arc ? new ArcPolicy(gpu) : new LruPolicy(), cpu);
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

            int hits = started.Lookup(step.Keys).OnGpu;
            int privateBlocks = (step.PrivateTokens + 3) / 4;
            var a = admitted.TryAdmit(step.Request, step.Keys, step.PrivateTokens);
            var s = started.TryStart(step.Request, step.Keys, step.Keys.Count - hits + privateBlocks);

            Assert.Equal(a, s);
            Assert.Equal((admitted.Stats, admitted.Tiers), (started.Stats, started.Tiers));
            Assert.Equal((admitted.CpuBlocks, admitted.DiskBlocks), (started.CpuBlocks, started.DiskBlocks));
            if (a is not null)
                step.Admitted();
        }

        Assert.True(admitted.Tiers.LoadedFromCpu + admitted.Tiers.LoadedFromDisk > 50, "too few loads");
    }

    /// <summary>
    /// The answer key for the step-by-step path with tiers. Requests start with a random number of blocks,
    /// sometimes fewer than their loadable ones, and grow at random. The lookup must predict each start, and
    /// every count and every key's tier must match the plain reference.
    /// </summary>
    [Theory]
    [InlineData(1, 6, 0)]
    [InlineData(2, 6, 6)]
    [InlineData(3, 10, 24)]
    [InlineData(4, 16, 40)]
    public void Matches_the_reference_tiers_when_requests_grow(int seed, int gpu, int cpu)
    {
        var cache = Lru(gpu, cpu);
        var reference = new ReferenceTiers(gpu, blockSize: 4, cpu);
        var rng = new Random(seed + 100);
        var running = new List<long>();
        var limits = new Random(seed + 200);
        var seen = new HashSet<ulong>();
        int partialLoads = 0, limitedStarts = 0;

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
                seen.UnionWith(step.Keys);
                // Half the starts may reuse only part of what is found. A lookup of the keys up to the limit finds
                // what a limited start reuses, since both stop at a prefix.
                int limit = limits.Next(2) == 0 ? int.MaxValue : limits.Next(0, step.Keys.Count + 1);
                var whole = cache.Lookup(step.Keys);
                var lookup = cache.Lookup(step.Keys.Take(limit).ToList());
                if (lookup != whole)
                    limitedStarts++;
                int first = rng.Next(2) == 0 ? lookup.Loadable + rng.Next(0, 3) : rng.Next(0, 3);
                long loadsBefore = cache.Tiers.LoadedFromCpu + cache.Tiers.LoadedFromDisk;

                var got = cache.TryStart(step.Request, step.Keys, first, limit);
                var expected = reference.TryStart(step.Request, step.Keys, first, limit);

                Assert.Equal(expected is null, got is null);
                if (got is { } g && expected is { } e)
                {
                    Assert.Equal((e.Hits, e.Misses, e.Private), (g.HitBlocks, g.MissBlocks, g.PrivateBlocks));
                    Assert.Equal(lookup.OnGpu, g.HitBlocks);
                    long loads = cache.Tiers.LoadedFromCpu + cache.Tiers.LoadedFromDisk - loadsBefore;
                    Assert.Equal(Math.Min(lookup.Loadable, first), loads);
                    if (first < lookup.Loadable)
                        partialLoads++;
                    step.Admitted();
                    running.Add(step.Request);
                }
            }

            if (running.Count > 0)
            {
                long request = running[rng.Next(running.Count)];
                int more = rng.Next(1, 4);
                Assert.Equal(reference.TryGrow(request, more), cache.TryGrow(request, more));
            }

            var t = cache.Tiers;
            Assert.Equal(
                (reference.LoadedFromCpu, reference.LoadedFromDisk, reference.Recomputed),
                (t.LoadedFromCpu, t.LoadedFromDisk, t.Recomputed));
            Assert.Equal(
                (reference.MovedToCpu, reference.MovedToDisk, reference.CopiesDropped),
                (t.MovedToCpu, t.MovedToDisk, t.CopiesDropped));
            Assert.Equal((reference.CpuCount, reference.DiskCount), (cache.CpuBlocks, cache.DiskBlocks));
            Assert.Equal(cache.Stats.MissBlocks, t.LoadedFromCpu + t.LoadedFromDisk + t.Recomputed);
            foreach (ulong key in seen)
            {
                Assert.Equal(
                    (reference.OnGpu(key), reference.OnCpu(key), reference.OnDisk(key)),
                    (cache.OnGpu(key), cache.OnCpu(key), cache.OnDisk(key)));
            }
        }

        var s = cache.Tiers;
        Assert.True(s.LoadedFromDisk > 20, $"only {s.LoadedFromDisk} loaded from disk");
        Assert.True(s.CopiesDropped > 10, $"only {s.CopiesDropped} copies dropped");
        Assert.True(partialLoads > 20, $"only {partialLoads} starts took fewer blocks than they could load");
        // Observed 659 to 738 limited starts across the four setups.
        Assert.True(limitedStarts > 50, $"only {limitedStarts} starts were cut by the limit");
    }
}
