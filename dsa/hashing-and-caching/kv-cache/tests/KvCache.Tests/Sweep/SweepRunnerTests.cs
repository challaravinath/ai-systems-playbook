using KvCache.Blocks;
using KvCache.Eviction;
using KvCache.Sweep;
using KvCache.Tests.Traces;
using KvCache.Tiers;
using KvCache.Traces;

namespace KvCache.Tests.Sweep;

public class SweepRunnerTests
{
    private const int BlockSize = 4;

    [Fact]
    public void A_gpu_only_row_matches_a_replay_done_by_hand()
    {
        var requests = TraceReplayTests.TreeWorkload(seed: 1, count: 300);
        var row = SweepRunner.Run(requests, BlockSize, new SweepCase("tree", GpuBlocks: 12, Policy.Lru, Window: 4, CpuBlocks: null));

        var cache = new PrefixCache(12, BlockSize, new LruPolicy());
        var counts = TraceReplay.Run(cache, requests, window: 4);
        var fitting = TraceReplay.Fitting(requests, cache);

        Assert.Equal(counts.Admitted, row.Admitted);
        Assert.Equal(counts.Skipped, row.Skipped);
        Assert.Equal(counts.EarlyReleases, row.EarlyReleases);
        Assert.Equal(cache.Stats.BlocksLookedUp, row.LookedUp);
        Assert.Equal(cache.Stats.HitBlocks, row.GpuHits);
        Assert.Equal(cache.Stats.MissBlocks, row.Recomputed);
        Assert.Equal(cache.Stats.Evictions, row.Evictions);
        Assert.Equal(cache.Stats.PeakHeld, row.PeakHeld);
        Assert.Equal(PrefixBound.Hits(fitting), row.Ceiling);
        Assert.Equal((0, 0, 0, 0, 0), (row.LoadedFromCpu, row.LoadedFromDisk, row.MovedToCpu, row.MovedToDisk, row.CopiesDropped));
        Assert.True(row.Skipped > 0 && row.Evictions > 0, "the workload should skip and evict");
    }

    [Fact]
    public void A_tiered_row_counts_loads_and_recomputes_only_what_was_not_loaded()
    {
        var requests = TraceReplayTests.TreeWorkload(seed: 2, count: 300);
        var row = SweepRunner.Run(requests, BlockSize, new SweepCase("tree", GpuBlocks: 12, Policy.Lru, Window: 2, CpuBlocks: 48));

        var cache = new TieredCache(12, BlockSize, new LruPolicy(), cpuCapacity: 48);
        TraceReplay.Run(cache, requests, window: 2);

        Assert.Equal(cache.Stats.HitBlocks, row.GpuHits);
        Assert.Equal(cache.Tiers.LoadedFromCpu, row.LoadedFromCpu);
        Assert.Equal(cache.Tiers.LoadedFromDisk, row.LoadedFromDisk);
        Assert.Equal(cache.Tiers.Recomputed, row.Recomputed);
        Assert.Equal(cache.Tiers.MovedToCpu, row.MovedToCpu);
        Assert.Equal(cache.Tiers.MovedToDisk, row.MovedToDisk);
        Assert.Equal(cache.Tiers.CopiesDropped, row.CopiesDropped);
        Assert.Equal(cache.Stats.MissBlocks, row.LoadedFromCpu + row.LoadedFromDisk + row.Recomputed);
        Assert.True(row.LoadedFromCpu > 0, "nothing came back from the CPU");
    }

    [Fact]
    public void Belady_gets_the_stream_of_the_requests_that_run_and_beats_lru()
    {
        var requests = TraceReplayTests.TreeWorkload(seed: 3, count: 300);

        var belady = SweepRunner.Run(requests, BlockSize, new SweepCase("tree", 12, Policy.Belady, 3, null));
        var lru = SweepRunner.Run(requests, BlockSize, new SweepCase("tree", 12, Policy.Lru, 3, null));

        Assert.True(belady.GpuHits > lru.GpuHits, $"Belady {belady.GpuHits}, LRU {lru.GpuHits}");
        Assert.True(belady.Skipped > 0, "nothing skipped, so Belady's stream wasn't really cut to the requests that run");
        Assert.True(belady.GpuHits <= belady.Ceiling);
    }

    [Fact]
    public void Arc_gets_the_gpu_size_as_its_capacity()
    {
        var requests = TraceReplayTests.TreeWorkload(seed: 4, count: 300);
        var row = SweepRunner.Run(requests, BlockSize, new SweepCase("tree", 12, Policy.Arc, 1, null));

        var cache = new PrefixCache(12, BlockSize, new ArcPolicy(12));
        TraceReplay.Run(cache, requests, window: 1);

        Assert.Equal(cache.Stats.HitBlocks, row.GpuHits);
    }

    [Fact]
    public void The_same_case_twice_gives_the_same_row()
    {
        var requests = TraceReplayTests.TreeWorkload(seed: 5, count: 300);
        var sweepCase = new SweepCase("tree", 10, Policy.Arc, 8, 40);

        Assert.Equal(SweepRunner.Run(requests, BlockSize, sweepCase), SweepRunner.Run(requests, BlockSize, sweepCase));
    }

    [Fact]
    public void A_grid_on_chained_keys_passes_every_check_with_nothing_to_report()
    {
        var rows = new List<SweepRow>();
        foreach (int seed in new[] { 7, 8, 9 })
        {
            var requests = TraceReplayTests.TreeWorkload(seed, count: 300);
            int roomForAll = requests.Sum(r => TraceReplay.BlocksNeeded(r, BlockSize));
            foreach (int gpu in new[] { 12, 20, roomForAll })
            foreach (int window in new[] { 1, 4 })
            {
                foreach (var policy in new[] { Policy.Lru, Policy.Arc, Policy.Belady })
                    rows.Add(SweepRunner.Run(requests, BlockSize, new SweepCase($"tree {seed}", gpu, policy, window, null)));
                foreach (var policy in new[] { Policy.Lru, Policy.Arc })
                    rows.Add(SweepRunner.Run(requests, BlockSize, new SweepCase($"tree {seed}", gpu, policy, window, 4 * gpu)));
            }
        }

        var report = SweepChecks.Check(rows);

        Assert.Empty(report.Failures);
        Assert.Empty(report.Findings);
        Assert.Contains(rows, r => r.Case.CpuBlocks is not null && r.Evictions == 0);
        Assert.Contains(rows, r => r.Case.CpuBlocks is not null && r.LoadedFromCpu > 0);
    }

    [Fact]
    public void Broken_cases_throw()
    {
        var requests = TraceReplayTests.TreeWorkload(seed: 6, count: 10);

        Assert.Throws<ArgumentException>(() => SweepRunner.Run(requests, BlockSize, new SweepCase("tree", 12, Policy.Belady, 1, 48)));
        Assert.Throws<ArgumentNullException>(() => SweepRunner.Run(null!, BlockSize, new SweepCase("tree", 12, Policy.Lru, 1, null)));
        Assert.Throws<ArgumentOutOfRangeException>(() => SweepRunner.Run(requests, BlockSize, new SweepCase("tree", 12, (Policy)9, 1, null)));
    }
}
