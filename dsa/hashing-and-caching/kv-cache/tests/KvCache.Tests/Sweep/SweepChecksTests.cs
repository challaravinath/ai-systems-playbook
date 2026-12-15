using KvCache.Sweep;

namespace KvCache.Tests.Sweep;

public class SweepChecksTests
{
    // A row with the fields the checks read set from the arguments; the rest are fixed and play no part.
    private static SweepRow Row(Policy policy, long hits, long ceiling = 100, long evictions = 5, int gpu = 10, int window = 1,
        int? cpu = null, long fromCpu = 0, long fromDisk = 0, string trace = "t") =>
        new(new SweepCase(trace, gpu, policy, window, cpu), Admitted: 50, Skipped: 0, EarlyReleases: 0, LookedUp: 200,
            Ceiling: ceiling, GpuHits: hits, LoadedFromCpu: fromCpu, LoadedFromDisk: fromDisk, Recomputed: 0,
            MovedToCpu: 0, MovedToDisk: 0, CopiesDropped: 0, Evictions: evictions, PeakHeld: 0);

    [Fact]
    public void Sound_rows_pass_with_nothing_to_report_and_an_equal_count_is_not_a_beat()
    {
        var report = SweepChecks.Check([Row(Policy.Lru, 40), Row(Policy.Arc, 70), Row(Policy.Belady, 70)]);

        Assert.Empty(report.Failures);
        Assert.Empty(report.Findings);
    }

    [Fact]
    public void Hits_above_the_ceiling_fail()
    {
        var report = SweepChecks.Check([Row(Policy.Lru, 101), Row(Policy.Belady, 90)]);

        Assert.Contains(report.Failures, f => f.Contains("ceiling") && f.Contains("LRU"));
    }

    [Fact]
    public void Tiered_hits_plus_loads_above_the_ceiling_fail()
    {
        var report = SweepChecks.Check([Row(Policy.Lru, 60, cpu: 40, fromCpu: 30, fromDisk: 11)]);

        Assert.Single(report.Failures);
    }

    [Fact]
    public void A_cache_that_evicts_nothing_must_reach_the_ceiling()
    {
        Assert.Single(SweepChecks.Check([Row(Policy.Arc, 99, evictions: 0), Row(Policy.Belady, 100)]).Failures);
        Assert.Empty(SweepChecks.Check([Row(Policy.Arc, 100, evictions: 0), Row(Policy.Belady, 100)]).Failures);
        Assert.Single(SweepChecks.Check([Row(Policy.Lru, 60, evictions: 0, cpu: 40, fromCpu: 30)]).Failures);
    }

    [Fact]
    public void A_policy_beating_belady_is_a_finding_not_a_failure()
    {
        var report = SweepChecks.Check([Row(Policy.Lru, 71), Row(Policy.Arc, 72), Row(Policy.Belady, 70)]);

        Assert.Empty(report.Failures);
        Assert.Equal(2, report.Findings.Count);
        Assert.Contains(report.Findings, f => f.StartsWith("LRU beat Belady"));
        Assert.Contains(report.Findings, f => f.StartsWith("ARC beat Belady"));
    }

    [Fact]
    public void Only_rows_with_the_same_gpu_size_and_window_are_compared_with_belady()
    {
        var rows = new[]
        {
            Row(Policy.Belady, 50, gpu: 10, window: 1),
            Row(Policy.Lru, 60, gpu: 10, window: 1, cpu: 40),
            Row(Policy.Belady, 70, gpu: 20, window: 1),
            Row(Policy.Lru, 60, gpu: 20, window: 1),
            Row(Policy.Belady, 70, gpu: 10, window: 8),
            Row(Policy.Lru, 60, gpu: 10, window: 8),
            Row(Policy.Belady, 70, trace: "other"),
            Row(Policy.Lru, 60, trace: "other"),
        };

        var report = SweepChecks.Check(rows);

        Assert.Empty(report.Failures);
        Assert.Empty(report.Findings);
    }

    [Fact]
    public void A_missing_belady_row_fails()
    {
        var report = SweepChecks.Check([Row(Policy.Lru, 40), Row(Policy.Belady, 70, trace: "other")]);

        var failure = Assert.Single(report.Failures);
        Assert.Contains("no Belady row", failure);
    }

    [Fact]
    public void A_case_reads_plainly_in_messages()
    {
        Assert.Equal("conv, 10 GPU blocks, LRU, window 8, no tiers", new SweepCase("conv", 10, Policy.Lru, 8, null).ToString());
        Assert.Equal("conv, 10 GPU blocks, ARC, window 1, CPU tier 40 blocks", new SweepCase("conv", 10, Policy.Arc, 1, 40).ToString());
        Assert.Throws<ArgumentOutOfRangeException>(() => ((Policy)9).Label());
    }

    [Fact]
    public void The_same_case_twice_fails()
    {
        var report = SweepChecks.Check([Row(Policy.Lru, 40), Row(Policy.Lru, 40), Row(Policy.Belady, 70)]);

        Assert.Contains(report.Failures, f => f.Contains("2 rows for one case"));
    }
}
