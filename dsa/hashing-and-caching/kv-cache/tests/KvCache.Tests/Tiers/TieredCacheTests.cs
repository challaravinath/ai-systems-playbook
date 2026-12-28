using KvCache.Blocks;
using KvCache.Eviction;
using KvCache.Tests.Blocks;
using KvCache.Tiers;

namespace KvCache.Tests.Tiers;

public class TieredCacheTests
{
    private static TieredCache Lru(int gpu, int cpu, bool diskTier = true) =>
        new(gpu, blockSize: 4, new LruPolicy(), cpu, diskTier);

    private static long _next;

    // Admits a request and releases it at once, so its blocks are kept and can be evicted.
    private static Admission Run(TieredCache cache, params ulong[] keys)
    {
        long request = _next++;
        var got = cache.TryAdmit(request, keys, privateTokens: 0);
        Assert.NotNull(got);
        cache.Release(request);
        return got.Value;
    }

    private static string Where(TieredCache cache, ulong key) =>
        (cache.OnGpu(key) ? "G" : "") + (cache.OnCpu(key) ? "C" : "") + (cache.OnDisk(key) ? "D" : "");

    [Fact]
    public void Evicted_blocks_move_down_and_a_disk_hit_moves_up()
    {
        var cache = Lru(gpu: 2, cpu: 1);
        Run(cache, 1);
        Run(cache, 2);
        Run(cache, 3);
        Run(cache, 4);

        Assert.Equal(["D", "C", "G", "G"], new ulong[] { 1, 2, 3, 4 }.Select(k => Where(cache, k)));
        Assert.Equal(new TierStats { Recomputed = 4, MovedToCpu = 2, MovedToDisk = 1 }, cache.Tiers);

        // 1 comes back from disk; making room evicts 3 to the CPU, which pushes 2 onto disk.
        Assert.Equal(new Admission(0, 1, 0), Run(cache, 1));

        Assert.Equal(["G", "D", "C", "G"], new ulong[] { 1, 2, 3, 4 }.Select(k => Where(cache, k)));
        Assert.Equal(new TierStats { LoadedFromDisk = 1, Recomputed = 4, MovedToCpu = 3, MovedToDisk = 2 }, cache.Tiers);
        Assert.Equal((2, 1, 1), (cache.Capacity, cache.CpuBlocks, cache.DiskBlocks));
    }

    [Fact]
    public void The_lookup_stops_at_the_first_key_found_nowhere_and_a_copy_after_it_is_dropped()
    {
        var cache = Lru(gpu: 3, cpu: 4);
        Run(cache, 10);
        Run(cache, 30);
        Run(cache, 40, 41, 42);
        Assert.Equal(["C", "C"], new ulong[] { 10, 30 }.Select(k => Where(cache, k)));

        // 10 is on the CPU, 20 is nowhere, so the lookup stops at 20 and 30 is computed again.
        Assert.Equal(new Admission(0, 3, 0), Run(cache, 10, 20, 30));

        Assert.Equal(["G", "G", "G"], new ulong[] { 10, 20, 30 }.Select(k => Where(cache, k)));
        Assert.Equal(["C", "C", "C"], new ulong[] { 40, 41, 42 }.Select(k => Where(cache, k)));
        Assert.Equal(
            new TierStats { LoadedFromCpu = 1, Recomputed = 7, MovedToCpu = 5, CopiesDropped = 1 },
            cache.Tiers);
        Assert.Equal(3, cache.CpuBlocks);
    }

    [Fact]
    public void A_key_cached_on_the_gpu_behind_a_miss_stops_the_lower_tier_lookup()
    {
        var cache = Lru(gpu: 4, cpu: 4);
        foreach (ulong key in new ulong[] { 1, 2, 3, 4, 5 })
            Run(cache, key);
        Assert.Equal("C", Where(cache, 1));

        // 1 loads from the CPU. 5 is on the GPU, but behind a GPU miss, so the GPU layer gives this request a
        // private block for it: recomputed, and the old copy of 5 stays cached.
        Assert.Equal(new Admission(0, 2, 0), Run(cache, 1, 5));

        Assert.Equal(new TierStats { LoadedFromCpu = 1, Recomputed = 6, MovedToCpu = 3 }, cache.Tiers);
        Assert.Equal(["G", "C", "C", "G", "G"], new ulong[] { 1, 2, 3, 4, 5 }.Select(k => Where(cache, k)));
    }

    [Fact]
    public void A_repeated_key_is_loaded_once()
    {
        var cache = Lru(gpu: 4, cpu: 4);
        foreach (ulong key in new ulong[] { 5, 6, 7, 8, 9 })
            Run(cache, key);
        Assert.Equal("C", Where(cache, 5));

        Assert.Equal(new Admission(0, 2, 0), Run(cache, 5, 5));

        Assert.Equal(new TierStats { LoadedFromCpu = 1, Recomputed = 6, MovedToCpu = 3 }, cache.Tiers);
        Assert.Equal(["G", "C", "C"], new ulong[] { 5, 6, 7 }.Select(k => Where(cache, k)));
    }

    [Fact]
    public void A_copy_evicted_and_cached_again_in_one_admission_is_dropped()
    {
        var cache = Lru(gpu: 2, cpu: 2);
        Run(cache, 5);
        Run(cache, 6);

        // 7 misses and its block comes from evicting 5. Then 5 is no longer on the GPU, so it is cached again,
        // and its block comes from evicting 6. The evicted copy of 5 doesn't move down: the GPU holds 5.
        Assert.Equal(new Admission(0, 2, 0), Run(cache, 7, 5));

        Assert.Equal(["G", "C", "G"], new ulong[] { 5, 6, 7 }.Select(k => Where(cache, k)));
        Assert.Equal(new TierStats { Recomputed = 4, MovedToCpu = 1, CopiesDropped = 1 }, cache.Tiers);
    }

    [Fact]
    public void A_copy_evicted_after_its_key_got_a_private_block_moves_down()
    {
        var cache = Lru(gpu: 2, cpu: 2);
        Run(cache, 1);

        // 9 takes the empty block. 1 is on the GPU behind that miss, so it gets a private block, and the only way
        // to find one is to evict the old copy of 1. The key no longer has a cached copy on the GPU, so it moves down.
        Assert.Equal(new Admission(0, 2, 0), Run(cache, 9, 1));

        Assert.Equal(["C", "G"], new ulong[] { 1, 9 }.Select(k => Where(cache, k)));
        Assert.Equal(new TierStats { Recomputed = 3, MovedToCpu = 1 }, cache.Tiers);
    }

    [Fact]
    public void A_refused_request_changes_no_tier()
    {
        var cache = Lru(gpu: 1, cpu: 2);
        Run(cache, 1);
        Run(cache, 2);
        Assert.NotNull(cache.TryAdmit(100, [2], privateTokens: 0));
        var before = cache.Tiers;

        Assert.Null(cache.TryAdmit(101, [1], privateTokens: 0));

        Assert.Equal(before, cache.Tiers);
        Assert.Equal("C", Where(cache, 1));
        Assert.Equal(1, cache.Stats.Refused);
    }

    [Fact]
    public void With_no_cpu_room_evictions_go_straight_to_disk()
    {
        var cache = Lru(gpu: 1, cpu: 0);
        Run(cache, 1);
        Run(cache, 2);
        Assert.Equal(new TierStats { Recomputed = 2, MovedToDisk = 1 }, cache.Tiers);

        Run(cache, 1);

        Assert.Equal(new TierStats { LoadedFromDisk = 1, Recomputed = 2, MovedToDisk = 2 }, cache.Tiers);
        Assert.Equal(["G", "D"], new ulong[] { 1, 2 }.Select(k => Where(cache, k)));
    }

    [Fact]
    public void Without_a_disk_tier_a_key_pushed_out_of_the_cpu_is_forgotten()
    {
        var cache = Lru(gpu: 2, cpu: 1, diskTier: false);
        foreach (ulong key in new ulong[] { 1, 2, 3, 4 })
            Run(cache, key);

        Assert.Equal(["", "C", "G", "G"], new ulong[] { 1, 2, 3, 4 }.Select(k => Where(cache, k)));
        Assert.Equal(new TierStats { Recomputed = 4, MovedToCpu = 2, DroppedFromCpu = 1 }, cache.Tiers);

        // 1 is computed again. Making room evicts 3 to the CPU, which pushes 2 out for good.
        Assert.Equal(new PrefixLookup(0, 0), cache.Lookup([1]));
        Run(cache, 1);
        Assert.Equal(["G", "", "C", "G"], new ulong[] { 1, 2, 3, 4 }.Select(k => Where(cache, k)));

        // 3 is still on the CPU, so it loads.
        Run(cache, 3);
        Assert.Equal(
            new TierStats { LoadedFromCpu = 1, Recomputed = 5, MovedToCpu = 4, DroppedFromCpu = 2 },
            cache.Tiers);
        Assert.Equal((1, 0), (cache.CpuBlocks, cache.DiskBlocks));
    }

    [Fact]
    public void Without_a_disk_tier_a_grow_that_evicts_also_forgets_what_the_cpu_pushes_out()
    {
        var cache = Lru(gpu: 2, cpu: 1, diskTier: false);
        Run(cache, 1);
        Run(cache, 2);
        Assert.NotNull(cache.TryStart(100, [3, 4], firstBlocks: 1));
        Assert.Equal("C", Where(cache, 1));

        // The grow takes a block for 4 by evicting 2, and 2 pushes 1 out of the CPU.
        Assert.True(cache.TryGrow(100, 1));

        Assert.Equal(["", "C", "G", "G"], new ulong[] { 1, 2, 3, 4 }.Select(k => Where(cache, k)));
        Assert.Equal(new TierStats { Recomputed = 4, MovedToCpu = 2, DroppedFromCpu = 1 }, cache.Tiers);
    }

    [Fact]
    public void With_no_cpu_room_and_no_disk_tier_every_eviction_is_forgotten()
    {
        var cache = Lru(gpu: 1, cpu: 0, diskTier: false);
        Run(cache, 1);
        Run(cache, 2);
        Run(cache, 1);

        Assert.Equal(new TierStats { Recomputed = 3, DroppedFromCpu = 2 }, cache.Tiers);
        Assert.Equal(["G", ""], new ulong[] { 1, 2 }.Select(k => Where(cache, k)));
    }

    [Fact]
    public void Belady_is_refused()
    {
        var belady = new BeladyPolicy([1UL]);

        Assert.Throws<ArgumentException>(() => new TieredCache(4, 4, belady, cpuCapacity: 8));
    }

    [Theory]
    [InlineData(1, 6, 0, true)]
    [InlineData(2, 6, 6, true)]
    [InlineData(3, 10, 24, true)]
    [InlineData(4, 16, 40, true)]
    [InlineData(1, 6, 0, false)]
    [InlineData(2, 6, 6, false)]
    [InlineData(3, 10, 24, false)]
    [InlineData(4, 16, 40, false)]
    public void Matches_the_reference_tiers(int seed, int gpu, int cpu, bool diskTier)
    {
        var cache = Lru(gpu, cpu, diskTier);
        var reference = new ReferenceTiers(gpu, blockSize: 4, cpu, diskTier);
        var seen = new HashSet<ulong>();

        foreach (var step in RandomSessions.Steps(seed, 4_000))
        {
            if (step.Release is { } done)
            {
                cache.Release(done);
                reference.Release(done);
                continue;
            }

            seen.UnionWith(step.Keys);
            var got = cache.TryAdmit(step.Request, step.Keys, step.PrivateTokens);
            var expected = reference.TryAdmit(step.Request, step.Keys, step.PrivateTokens);

            Assert.Equal(expected is null, got is null);
            if (got is { } g && expected is { } e)
            {
                Assert.Equal((e.Hits, e.Misses, e.Private), (g.HitBlocks, g.MissBlocks, g.PrivateBlocks));
                step.Admitted();
            }

            var t = cache.Tiers;
            Assert.Equal(
                (reference.LoadedFromCpu, reference.LoadedFromDisk, reference.Recomputed),
                (t.LoadedFromCpu, t.LoadedFromDisk, t.Recomputed));
            Assert.Equal(
                (reference.MovedToCpu, reference.MovedToDisk, reference.CopiesDropped, reference.DroppedFromCpu),
                (t.MovedToCpu, t.MovedToDisk, t.CopiesDropped, t.DroppedFromCpu));
            Assert.Equal((reference.CpuCount, reference.DiskCount), (cache.CpuBlocks, cache.DiskBlocks));
            foreach (ulong key in seen)
            {
                Assert.Equal(
                    (reference.OnGpu(key), reference.OnCpu(key), reference.OnDisk(key)),
                    (cache.OnGpu(key), cache.OnCpu(key), cache.OnDisk(key)));
            }
        }

        // Every path is exercised. Observed counts across these eight runs: CPU loads 812 or more when the CPU tier
        // has room; with a disk tier, disk loads 88 or more; without one, keys pushed out of the CPU 133 or more;
        // dropped copies 29 or more, but only 8 with neither CPU room nor disk, where no lower-tier copy exists.
        var s = cache.Tiers;
        Assert.True(cpu == 0 || s.LoadedFromCpu > 500, $"only {s.LoadedFromCpu} loaded from the CPU");
        Assert.True(!diskTier || s.LoadedFromDisk > 50, $"only {s.LoadedFromDisk} loaded from disk");
        Assert.True(diskTier || s.DroppedFromCpu > 100, $"only {s.DroppedFromCpu} pushed out of the CPU");
        Assert.True(s.CopiesDropped > (cpu == 0 && !diskTier ? 4 : 10), $"only {s.CopiesDropped} copies dropped");
    }

    [Theory]
    [InlineData(1, 6, 6, true)]
    [InlineData(2, 10, 0, true)]
    [InlineData(3, 16, 40, true)]
    [InlineData(1, 6, 6, false)]
    [InlineData(2, 10, 0, false)]
    [InlineData(3, 16, 40, false)]
    public void Every_key_lives_in_one_tier_and_every_block_is_counted(int seed, int gpu, int cpu, bool diskTier)
    {
        foreach (IEvictionPolicy policy in new IEvictionPolicy[] { new LruPolicy(), new ArcPolicy(gpu), new ArcPolicy(gpu, byRelease: true) })
        {
            var cache = new TieredCache(gpu, blockSize: 4, policy, cpu, diskTier);
            var seen = new HashSet<ulong>();

            foreach (var step in RandomSessions.Steps(seed, 4_000))
            {
                if (step.Release is { } done)
                {
                    cache.Release(done);
                    continue;
                }

                seen.UnionWith(step.Keys);
                if (cache.TryAdmit(step.Request, step.Keys, step.PrivateTokens) is not null)
                    step.Admitted();

                var t = cache.Tiers;
                var gpuStats = cache.Stats;
                Assert.Equal(gpuStats.MissBlocks, t.LoadedFromCpu + t.LoadedFromDisk + t.Recomputed);
                Assert.Equal(
                    gpuStats.Evictions - t.LoadedFromCpu - t.LoadedFromDisk - t.CopiesDropped - t.DroppedFromCpu,
                    cache.CpuBlocks + cache.DiskBlocks);
                Assert.True(cache.CpuBlocks <= cpu);
                Assert.True(diskTier ? t.DroppedFromCpu == 0 : cache.DiskBlocks + t.LoadedFromDisk + t.MovedToDisk == 0);
                Assert.All(seen, key => Assert.True(Where(cache, key).Length <= 1, $"key {key} is in {Where(cache, key)}"));
            }
        }
    }
}
