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
    public void An_early_release_forgets_a_half_done_block_in_every_tier()
    {
        var cache = Lru(gpu: 3, cpu: 4);
        cache.TryStart(0, [1, 2, 3], firstBlocks: 3);

        cache.Release(0, keepBlocks: 2);

        Assert.True(cache.OnGpu(1) && cache.OnGpu(2));
        Assert.False(cache.OnGpu(3) || cache.OnCpu(3) || cache.OnDisk(3));
        Assert.Equal(new PrefixLookup(2, 0), cache.Lookup([1, 2, 3]));

        // The emptied block is taken first, then keys 2 and 1 are evicted and move down. Key 3 never does.
        Assert.NotNull(cache.TryStart(1, [7, 8, 9], firstBlocks: 3));
        Assert.Equal(2L, cache.Tiers.MovedToCpu);
        Assert.True(cache.OnCpu(1) && cache.OnCpu(2) && !cache.OnCpu(3));
        Assert.Throws<KeyNotFoundException>(() => cache.Release(0, keepBlocks: 0));
    }

    [Fact]
    public void Arc_under_the_tiers_hears_that_a_key_was_forgotten()
    {
        var arc = new ArcPolicy(3);
        var cache = new TieredCache(3, blockSize: 4, arc, cpuCapacity: 4);
        cache.TryStart(0, [1, 2, 3], firstBlocks: 3);

        cache.Release(0, keepBlocks: 2);

        Assert.Equal([1UL, 2UL], arc.CachedKeys.Order());
    }

    [Fact]
    public void A_request_released_early_and_started_again_forgets_its_first_run()
    {
        var cache = Lru(gpu: 8, cpu: 4);
        cache.TryStart(0, [1, 2, 3], firstBlocks: 1);
        cache.Release(0, keepBlocks: 1);
        cache.TryStart(0, [7], firstBlocks: 1);
        long computed = cache.Tiers.Recomputed;

        Assert.True(cache.TryGrow(0, 1));

        Assert.Equal(computed, cache.Tiers.Recomputed);
        Assert.False(cache.OnGpu(2));
    }

    [Fact]
    public void An_early_release_must_keep_the_blocks_loaded_at_the_start()
    {
        var cache = FiveSixOnGpuOneTwoOnCpu();
        cache.TryStart(0, [1, 3], firstBlocks: 2);
        Assert.Equal(1L, cache.Tiers.LoadedFromCpu);

        // Key 1 was loaded, so it is full; only key 3's block can be forgotten.
        Assert.Throws<ArgumentOutOfRangeException>(() => cache.Release(0, keepBlocks: 0));
        cache.Release(0, keepBlocks: 1);

        Assert.True(cache.OnGpu(1));
        Assert.False(cache.OnGpu(3) || cache.OnCpu(3) || cache.OnDisk(3));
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
    [InlineData(1, 6, 0, true)]
    [InlineData(2, 6, 6, true)]
    [InlineData(3, 10, 24, true)]
    [InlineData(4, 16, 40, true)]
    [InlineData(1, 6, 0, false)]
    [InlineData(2, 6, 6, false)]
    [InlineData(3, 10, 24, false)]
    [InlineData(4, 16, 40, false)]
    public void Matches_the_reference_tiers_when_requests_grow(int seed, int gpu, int cpu, bool diskTier)
    {
        var cache = new TieredCache(gpu, blockSize: 4, new LruPolicy(), cpu, diskTier);
        var reference = new ReferenceTiers(gpu, blockSize: 4, cpu, diskTier);
        var rng = new Random(seed + 100);
        var running = new List<long>();
        var seen = new HashSet<ulong>();
        int partialLoads = 0;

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
                var lookup = cache.Lookup(step.Keys);
                int first = rng.Next(2) == 0 ? lookup.Loadable + rng.Next(0, 3) : rng.Next(0, 3);
                long loadsBefore = cache.Tiers.LoadedFromCpu + cache.Tiers.LoadedFromDisk;

                var got = cache.TryStart(step.Request, step.Keys, first);
                var expected = reference.TryStart(step.Request, step.Keys, first);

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
                (reference.MovedToCpu, reference.MovedToDisk, reference.CopiesDropped, reference.DroppedFromCpu),
                (t.MovedToCpu, t.MovedToDisk, t.CopiesDropped, t.DroppedFromCpu));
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
        // With neither CPU room nor disk there is no lower tier, so nothing can load and few copies are dropped (7).
        // Without disk, keys pushed out of the CPU: 141 or more.
        bool lowerTier = cpu > 0 || diskTier;
        Assert.True(!diskTier || s.LoadedFromDisk > 20, $"only {s.LoadedFromDisk} loaded from disk");
        Assert.True(diskTier || s.DroppedFromCpu > 100, $"only {s.DroppedFromCpu} pushed out of the CPU");
        Assert.True(s.CopiesDropped > (lowerTier ? 10 : 4), $"only {s.CopiesDropped} copies dropped");
        Assert.True(!lowerTier || partialLoads > 20, $"only {partialLoads} starts took fewer blocks than they could load");
    }
}
