using KvCache.Sweep;
using KvCache.Tests.Traces;
using KvCache.Traces;

namespace KvCache.Tests.Sweep;

public class SweepGridTests
{
    private static TraceRequest Req(int privateTokens, params ulong[] keys) => new(0, keys, privateTokens, keys.Length * 4, privateTokens);

    // 200 distinct keys over 100 requests, with every key used twice.
    private static List<TraceRequest> TwoHundredKeys() =>
        Enumerable.Range(0, 100).Select(i => Req(0, (ulong)(i % 50) * 4 + 1, (ulong)(i % 50) * 4 + 2, (ulong)(i % 50) * 4 + 3, (ulong)(i % 50) * 4 + 4))
            .ToList();

    [Fact]
    public void Unique_blocks_count_each_key_once()
    {
        Assert.Equal(200, SweepGrid.UniqueBlocks(TwoHundredKeys()));
        Assert.Equal(0, SweepGrid.UniqueBlocks([]));
    }

    [Fact]
    public void Room_for_all_is_every_request_with_no_sharing()
    {
        Assert.Equal((2 + 2) + 2 + 1, SweepGrid.RoomForAll([Req(5, 1, 2), Req(0, 1, 2), Req(1)], blockSize: 4));
    }

    [Fact]
    public void Gpu_sizes_are_shares_of_the_unique_blocks_plus_room_for_all()
    {
        var requests = TwoHundredKeys();

        var sizes = SweepGrid.GpuSizes(requests, blockSize: 4);

        // 1%, 2%, 5%, 10% and 25% of 200, then room for all (100 requests x 4 blocks).
        Assert.Equal([2, 4, 10, 20, 50, 400], sizes);
    }

    [Fact]
    public void A_size_on_the_half_rounds_up()
    {
        // 1% of 150 unique blocks is 1.5 blocks: 2, not 1.
        var requests = Enumerable.Range(0, 50).Select(i => Req(0, (ulong)(3 * i + 1), (ulong)(3 * i + 2), (ulong)(3 * i + 3))).ToList();

        Assert.Equal(2, SweepGrid.GpuSizes(requests, blockSize: 4, shares: [0.01])[0]);
    }

    [Fact]
    public void Tiny_traces_get_at_least_one_block_and_no_size_twice()
    {
        var requests = new[] { Req(0, 1), Req(0, 2) };

        var sizes = SweepGrid.GpuSizes(requests, blockSize: 4);

        Assert.Equal([1, 2], sizes);
    }

    [Fact]
    public void Each_gpu_size_and_window_gets_three_policies_alone_and_two_with_a_cpu_tier()
    {
        var cases = SweepGrid.Cases("conv", TwoHundredKeys(), blockSize: 4);

        Assert.Equal(6 * 4 * 5, cases.Count);
        Assert.Equal(cases.Count, cases.Distinct().Count());
        Assert.All(cases, c => Assert.Equal("conv", c.Trace));
        Assert.Equal([1, 8, 32, 128], cases.Select(c => c.Window).Distinct().Order());
        Assert.DoesNotContain(cases, c => c.Policy == Policy.Belady && c.CpuBlocks is not null);
        Assert.All(cases.Where(c => c.CpuBlocks is not null), c => Assert.Equal(4 * c.GpuBlocks, c.CpuBlocks));
        Assert.Equal(2 * 6 * 4, cases.Count(c => c.CpuBlocks is not null));
    }

    [Fact]
    public void Shares_and_windows_can_be_narrowed_for_a_small_run()
    {
        var cases = SweepGrid.Cases("conv", TwoHundredKeys(), blockSize: 4, shares: [0.05], windows: [8]);

        Assert.Equal([10, 400], cases.Select(c => c.GpuBlocks).Distinct().Order());
        Assert.Equal(2 * 5, cases.Count);
    }

    [Fact]
    public void Broken_calls_throw()
    {
        Assert.Throws<ArgumentNullException>(() => SweepGrid.Cases("t", null!, 4));
        Assert.Throws<ArgumentOutOfRangeException>(() => SweepGrid.Cases("t", TwoHundredKeys(), 4, shares: [0]));
        Assert.Throws<ArgumentOutOfRangeException>(() => SweepGrid.Cases("t", TwoHundredKeys(), 4, shares: [1.5]));
        Assert.Throws<ArgumentOutOfRangeException>(() => SweepGrid.Cases("t", TwoHundredKeys(), 4, windows: [0]));
        Assert.Throws<ArgumentOutOfRangeException>(() => SweepGrid.Cases("t", TwoHundredKeys(), 4, shares: [double.NaN]));
        Assert.Throws<ArgumentException>(() => SweepGrid.Cases("t", [], 4));
        Assert.Throws<ArgumentException>(() => SweepGrid.Cases("t", [Req(0)], 4));
        foreach (string name in new[] { "", "a,b", "a\"b", "a\nb", "a\rb" })
            Assert.Throws<ArgumentException>(() => SweepGrid.Cases(name, TwoHundredKeys(), 4));
    }

    [Fact]
    public void A_window_given_twice_is_run_once()
    {
        var cases = SweepGrid.Cases("conv", TwoHundredKeys(), blockSize: 4, shares: [0.05], windows: [8, 8]);

        Assert.Equal(2 * 5, cases.Count);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void At_room_for_all_every_case_evicts_nothing_and_reaches_the_ceiling(int seed)
    {
        var requests = TraceReplayTests.TreeWorkload(seed, count: 200);
        int roomForAll = SweepGrid.RoomForAll(requests, blockSize: 4);

        var rows = SweepGrid.Cases("tree", requests, blockSize: 4, shares: [0.05])
            .Select(c => SweepRunner.Run(requests, 4, c)).ToList();

        Assert.Empty(SweepChecks.Check(rows).Failures);
        var control = rows.Where(r => r.Case.GpuBlocks == roomForAll).ToList();
        Assert.Equal(4 * 5, control.Count);
        Assert.All(control, r => Assert.Equal((0L, 0L, 0L, r.Ceiling), (r.Evictions, r.EarlyReleases, r.Skipped, r.GpuHits)));
        Assert.Contains(rows, r => r.Case.GpuBlocks != roomForAll && r.Evictions > 0);
    }
}
