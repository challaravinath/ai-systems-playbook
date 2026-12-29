using KvCache.Blocks;
using KvCache.Scheduling;
using KvCache.Sweep;
using KvCache.Tiers;

namespace KvCache.Tests.Sweep;

public class SchedulerGridTests
{
    [Fact]
    public void Every_combination_appears_once()
    {
        var cases = SchedulerGrid.Cases(["conversation", "toolagent"]);

        // 2 traces x 3 loads x 4 ways to meet pressure x 3 policies x 7 speeds x 3 GPU sizes.
        Assert.Equal(1512, cases.Count);
        Assert.Equal(cases.Count, cases.Distinct().Count());
        Assert.Equal([0.5, 1.0, 2.0], cases.Select(c => c.Load).Distinct().Order());
        Assert.Equal(Enum.GetValues<Speeds>(), cases.Select(c => c.Speeds).Distinct().Order());
        Assert.Equal([0.5, 0.75, 1.0], cases.Select(c => c.GpuShare).Distinct().Order());
        Assert.Equal(["LRU", "ARC", "ARC-release"], cases.Select(c => c.Policy).Distinct());
        Assert.Equal(Enum.GetValues<Pressure>(), cases.Select(c => c.Pressure).Distinct().Order());
    }

    [Fact]
    public void The_swap_check_runs_recompute_and_three_swap_sizes()
    {
        var cases = SchedulerGrid.SwapCases(["conversation", "toolagent"]);

        // 2 traces x 3 loads x 3 GPU sizes x (recompute, and swap with 4, 16 and 64 GiB).
        Assert.Equal(72, cases.Count);
        Assert.Equal(cases.Count, cases.Distinct().Count());
        Assert.All(cases, c => Assert.Equal(("LRU", Speeds.Normal), (c.Policy, c.Speeds)));
        Assert.Equal([0.5, 1.0, 2.0], cases.Select(c => c.Load).Distinct().Order());
        Assert.Equal([0.5, 0.75, 1.0], cases.Select(c => c.GpuShare).Distinct().Order());
        Assert.Equal([(Pressure.Recompute, 4.0), (Pressure.Swap, 4.0), (Pressure.Swap, 16.0), (Pressure.Swap, 64.0)],
            cases.Select(c => (c.Pressure, c.SwapGiB)).Distinct());
        // Recompute and 4 GiB are the sweep's own cases, so their rows must match the sweep's.
        Assert.Equal(36, cases.Intersect(SchedulerGrid.Cases(["conversation", "toolagent"])).Count());
    }

    [Theory]
    [InlineData(4, 64)]
    [InlineData(16, 256)]
    [InlineData(64, 1024)]
    [InlineData(0, 0)]
    public void Swap_space_is_given_in_gib_and_only_swap_runs_have_it(double gib, int blocks)
    {
        Assert.Equal(blocks, SchedulerGrid.Options(Pressure.Swap, gib).SwapBlocks);
        Assert.Equal(0, SchedulerGrid.Options(Pressure.Recompute, gib).SwapBlocks);
        Assert.Equal(0, SchedulerGrid.Options(Pressure.CpuTier, gib).SwapBlocks);
    }

    [Fact]
    public void Only_the_charged_tier_pays_for_moves_down()
    {
        Assert.Equal([Pressure.CpuTierCharged],
            Enum.GetValues<Pressure>().Where(p => SchedulerGrid.Options(p).ChargeMovesDown));
    }

    [Fact]
    public void The_reference_case_is_the_one_the_base_speed_is_found_with()
    {
        var reference = SchedulerGrid.Reference("conversation", Speeds.HostLinkHalf);

        Assert.Equal(new SchedulerCase("conversation", 1, Pressure.Recompute, "LRU", Speeds.HostLinkHalf, 1), reference);
        Assert.Contains(reference, SchedulerGrid.Cases(["conversation"]));
    }

    [Fact]
    public void Gpu_sizes_are_shares_of_the_blocks_that_fit_beside_the_weights()
    {
        // 952 blocks of 512 by published sizes (B9a-1); memory doesn't change with the hardware speed.
        Assert.Equal(952, SchedulerGrid.GpuBlocks(1));
        Assert.Equal(714, SchedulerGrid.GpuBlocks(0.75));
        Assert.Equal(476, SchedulerGrid.GpuBlocks(0.5));
        // A share that doesn't divide evenly rounds down: 0.3 x 952 = 285.6.
        Assert.Equal(285, SchedulerGrid.GpuBlocks(0.3));
    }

    [Fact]
    public void Swap_space_is_vllm_v0s_default_of_4_gib_in_blocks()
    {
        // 4 x 2^30 bytes / 67,108,864 bytes per block of 512.
        Assert.Equal(64, SchedulerGrid.SwapBlocks);
    }

    [Theory]
    [InlineData(Speeds.Normal, 2039.0, 312.0, 26.0)]
    [InlineData(Speeds.ComputeHalf, 2039.0, 156.0, 26.0)]
    [InlineData(Speeds.ComputeDouble, 2039.0, 624.0, 26.0)]
    [InlineData(Speeds.BandwidthHalf, 1019.5, 312.0, 26.0)]
    [InlineData(Speeds.BandwidthDouble, 4078.0, 312.0, 26.0)]
    [InlineData(Speeds.HostLinkHalf, 2039.0, 312.0, 13.0)]
    [InlineData(Speeds.HostLinkDouble, 2039.0, 312.0, 52.0)]
    public void Each_speeds_case_changes_one_speed_and_never_the_memory(Speeds speeds, double bandwidth, double tflops, double hostLink)
    {
        var cost = SchedulerGrid.Cost(speeds);

        Assert.Equal((bandwidth, tflops, hostLink, 80.0),
            (cost.Hardware.MemoryBandwidthGBps, cost.Hardware.PeakTflops, cost.Hardware.HostLinkGBps, cost.Hardware.MemoryGB));
        Assert.Equal(ModelProfile.Llama3_8B, cost.Model);
    }

    [Fact]
    public void Changing_one_speed_changes_the_shape_of_a_step_not_just_its_length()
    {
        // All speeds at once would scale every step alike, which the base speed cancels. One at a time moves the
        // batch size where compute starts to cost more than reading the weights, or the cost of copies alone.
        double knee = SchedulerGrid.Cost(Speeds.Normal).KneeTokens;

        Assert.Equal(knee * 2, SchedulerGrid.Cost(Speeds.ComputeDouble).KneeTokens, 6);
        Assert.Equal(knee / 2, SchedulerGrid.Cost(Speeds.BandwidthDouble).KneeTokens, 6);
        Assert.Equal(knee, SchedulerGrid.Cost(Speeds.HostLinkDouble).KneeTokens, 6);
        var normal = SchedulerGrid.Cost(Speeds.Normal);
        var slowLink = SchedulerGrid.Cost(Speeds.HostLinkHalf);
        Assert.Equal(normal.StepMs(1, 0, 0, 512), slowLink.StepMs(1, 0, 0, 512), 9);
        Assert.Equal(2 * (normal.StepMs(1, 0, 4, 512) - normal.StepMs(1, 0, 0, 512)),
            slowLink.StepMs(1, 0, 4, 512) - slowLink.StepMs(1, 0, 0, 512), 6);
    }

    [Theory]
    [InlineData(Pressure.Recompute, PreemptionMode.Recompute, 0)]
    [InlineData(Pressure.Swap, PreemptionMode.Swap, 64)]
    [InlineData(Pressure.CpuTier, PreemptionMode.Recompute, 0)]
    [InlineData(Pressure.CpuTierCharged, PreemptionMode.Recompute, 0)]
    public void Scheduler_settings_are_vllms_a100_server_defaults(Pressure pressure, PreemptionMode mode, int swapBlocks)
    {
        var options = SchedulerGrid.Options(pressure);

        Assert.Equal((2048, 256, true), (options.TokenBudget, options.MaxRunning, options.ChunkedPrefill));
        Assert.Equal((mode, swapBlocks), (options.Preemption, options.SwapBlocks));
    }

    [Fact]
    public void Each_case_gets_a_fresh_cache_of_its_size_with_a_cpu_tier_only_when_asked()
    {
        var gpuOnly = SchedulerGrid.Cache(new SchedulerCase("t", 1, Pressure.Recompute, "ARC", Speeds.Normal, 0.75));
        var swap = SchedulerGrid.Cache(new SchedulerCase("t", 1, Pressure.Swap, "LRU", Speeds.Normal, 1));
        var tiered = SchedulerGrid.Cache(new SchedulerCase("t", 1, Pressure.CpuTier, "LRU", Speeds.Normal, 0.5));

        Assert.IsType<PrefixCache>(gpuOnly);
        Assert.IsType<PrefixCache>(swap);
        Assert.IsType<TieredCache>(tiered);
        Assert.Equal((714, 952, 476), (gpuOnly.Capacity, swap.Capacity, tiered.Capacity));
        Assert.All([gpuOnly, swap, tiered], c => Assert.Equal(512, c.BlockSize));
        Assert.NotSame(gpuOnly, SchedulerGrid.Cache(new SchedulerCase("t", 1, Pressure.Recompute, "ARC", Speeds.Normal, 0.75)));
    }

    [Theory]
    [InlineData("LRU", 475)]
    [InlineData("ARC", 0)]
    [InlineData("ARC-release", 475)]
    public void Each_policy_gives_up_its_own_end_of_a_prompt_first(string policy, int stillFound)
    {
        var cache = SchedulerGrid.Cache(new SchedulerCase("t", 1, Pressure.Recompute, policy, Speeds.Normal, 0.5));
        ulong[] prompt = [.. Enumerable.Range(1, 476).Select(k => (ulong)k)];
        Assert.NotNull(cache.TryAdmit(1, prompt, privateTokens: 0));
        cache.Release(1);

        // The prompt filled the GPU, so one new block evicts one of its blocks.
        Assert.NotNull(cache.TryAdmit(2, [9_999], privateTokens: 0));

        Assert.Equal(stillFound, cache.Lookup(prompt).OnGpu);
    }

    [Theory]
    [InlineData(Pressure.CpuTier)]
    [InlineData(Pressure.CpuTierCharged)]
    public void The_cpu_tier_holds_four_times_the_gpu_and_forgets_the_rest(Pressure pressure)
    {
        var cache = (TieredCache)SchedulerGrid.Cache(new SchedulerCase("t", 1, pressure, "LRU", Speeds.Normal, 0.5));

        // Six requests that each fill the 476-block GPU: the last is on the GPU, four fit in CPU memory, and the
        // first is gone.
        for (int i = 0; i < 6; i++)
        {
            ulong[] keys = [.. Enumerable.Range(0, 476).Select(k => (ulong)(i * 1_000 + k + 1))];
            Assert.NotNull(cache.TryAdmit(i, keys, privateTokens: 0));
            cache.Release(i);
        }

        Assert.Equal((4 * 476, 0), (cache.CpuBlocks, cache.DiskBlocks));
        Assert.Equal((476L, 0L), (cache.Tiers.DroppedFromCpu, cache.Tiers.MovedToDisk));
    }

    [Fact]
    public void Bad_input_is_refused()
    {
        Assert.Throws<ArgumentNullException>(() => SchedulerGrid.Cases(null!));
        Assert.Throws<ArgumentException>(() => SchedulerGrid.Cases([]));
        Assert.Throws<ArgumentException>(() => SchedulerGrid.Cases(["a", "a"]));
        Assert.Throws<ArgumentNullException>(() => SchedulerGrid.SwapCases(null!));
        Assert.Throws<ArgumentException>(() => SchedulerGrid.SwapCases([]));
        Assert.Throws<ArgumentException>(() => SchedulerGrid.SwapCases(["a", "a"]));
        Assert.Throws<ArgumentOutOfRangeException>(() => SchedulerGrid.Options(Pressure.Swap, -1));
        Assert.Throws<ArgumentException>(() => SchedulerGrid.Cache(new SchedulerCase("t", 1, Pressure.Recompute, "Belady", Speeds.Normal, 1)));
        Assert.Throws<ArgumentOutOfRangeException>(() => SchedulerGrid.GpuBlocks(0));
        Assert.Throws<ArgumentOutOfRangeException>(() => SchedulerGrid.GpuBlocks(1.5));
        Assert.Throws<ArgumentOutOfRangeException>(() => SchedulerGrid.Cost((Speeds)99));
    }
}
