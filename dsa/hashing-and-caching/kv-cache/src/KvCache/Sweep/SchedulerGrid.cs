using KvCache.Blocks;
using KvCache.Eviction;
using KvCache.Scheduling;
using KvCache.Tiers;

namespace KvCache.Sweep;

/// <summary>How a run meets memory pressure.</summary>
public enum Pressure
{
    /// <summary>Pre-empt by recompute, vLLM V1's way, on the GPU alone.</summary>
    Recompute,
    /// <summary>Pre-empt by swapping to CPU memory, vLLM V0's way, with the case's swap space.</summary>
    Swap,
    /// <summary>
    /// Pre-empt by recompute, with a CPU tier below the GPU that evicted blocks drop into and load back from. No disk.
    /// Loading back costs its full copy time. Dropping down is free, the best case for that half of the copying.
    /// </summary>
    CpuTier,
    /// <summary>The same tier, with the full copy time charged for blocks dropping down too, the worst case for it.</summary>
    CpuTierCharged,
}

/// <summary>
/// Which of the cost model's speeds is changed, and how, for its sensitivity check. Each is changed alone: changing
/// all of them by the same factor only rescales time, which the base speed then cancels, and would check nothing.
/// </summary>
public enum Speeds
{
    /// <summary>The published speeds with the cost model's labelled efficiencies.</summary>
    Normal,
    /// <summary>Compute at half speed: the batch size where arithmetic, attention aside, starts to cost more than reading weights halves.</summary>
    ComputeHalf,
    ComputeDouble,
    /// <summary>Memory bandwidth at half speed: reading weights and KV costs twice as much.</summary>
    BandwidthHalf,
    /// <summary>
    /// Memory bandwidth at double speed. With the labelled efficiency of 0.6 this is above the published peak: a
    /// bracket on that efficiency, not a real GPU.
    /// </summary>
    BandwidthDouble,
    /// <summary>The CPU to GPU link at half speed: swap and tier copies cost twice as much against recompute.</summary>
    HostLinkHalf,
    HostLinkDouble,
}

/// <summary>
/// One run of the Part B sweep. <see cref="Load"/> multiplies the trace's base speed (0.5, 1 or 2).
/// <see cref="GpuShare"/> is the share of <see cref="SchedulerGrid.GpuBlocks"/>'s estimate the GPU gets.
/// <see cref="SwapGiB"/> is the swap space; only swap runs use it.
/// </summary>
public sealed record SchedulerCase(
    string Trace, double Load, Pressure Pressure, string Policy, Speeds Speeds, double GpuShare, double SwapGiB = SchedulerGrid.SwapSpaceGiB);

/// <summary>
/// The Part B sweep: Llama-3-8B on one simulated A100 80GB, replaying each trace slower than recorded (one GPU can't
/// serve a cluster's trace at its own speed), at half its base speed, at it and at twice it. Every combination of how
/// pressure is met, the eviction policy (<see cref="Policies"/>), the cost model's speeds as published or with one of
/// them halved or doubled (<see cref="Speeds"/>), and the GPU at all, three quarters and half of the blocks estimated
/// to fit. The base speed is found per trace and speeds, with <see cref="Reference"/>: at load 1 that case is just able to keep up.
/// <para>
/// Scheduler settings are vLLM's defaults for an A100 serving requests through its API server: a budget of 2048
/// tokens a step and at most 256 requests running (arg_utils.py; the A100 is kept off the larger H100 defaults,
/// "Setting large `max_num_batched_tokens` for A100 reduces throughput"), with chunked prefill on, as vLLM sets it
/// for models that support it. In the sweep, swap space is V0's default, "swap_space: float = 4  # GiB" (v0.6.3). Swap runs
/// mix versions: V0 had swap but, for this model, chunked prefill off and a budget of 8192; no vLLM release ran swap
/// with today's defaults. With 64 blocks the swap space holds a few long requests, so in the sweep about a
/// third of pre-emptions in swap runs fell back to recompute (this project's choice); report swaps next to pre-emptions.
/// <see cref="SwapCases"/> is a smaller set of runs with more swap space.
/// </para>
/// </summary>
public static class SchedulerGrid
{
    public const int BlockSize = 512;
    public const int TokenBudget = 2048;
    public const int MaxRunning = 256;
    public const bool ChunkedPrefill = true;
    public const double SwapSpaceGiB = 4;

    /// <summary>
    /// Below the base speed, at it, and past it. Not 4: in a trial on both traces at the published speeds and the whole
    /// GPU, before the clock counted attention arithmetic, every cache and pre-emption count at 4 was the same as at 2,
    /// where requests already queue for most of the run.
    /// </summary>
    public static readonly IReadOnlyList<double> Loads = [0.5, 1, 2];
    public static readonly IReadOnlyList<double> GpuShares = [1, 0.75, 0.5];

    /// <summary>
    /// LRU, the paper's ARC, and ARC with its lists ordered by release (<see cref="ArcPolicy"/>). The third was added
    /// after seeing the first two's results: compare their recomputed tokens per pre-emption.
    /// </summary>
    public static readonly IReadOnlyList<string> Policies = ["LRU", "ARC", "ARC-release"];

    /// <summary>V0's default, then 4 and 16 times it, for <see cref="SwapCases"/>.</summary>
    public static readonly IReadOnlyList<double> SwapSizesGiB = [SwapSpaceGiB, 16, 64];

    private static readonly ModelProfile Model = ModelProfile.Llama3_8B;
    private static readonly HardwareProfile Gpu = HardwareProfile.A100Sxm80GB;

    /// <summary>Every case for these traces.</summary>
    public static IReadOnlyList<SchedulerCase> Cases(IReadOnlyList<string> traces)
    {
        CheckTraces(traces);
        return [.. from trace in traces
                   from speeds in Enum.GetValues<Speeds>()
                   from load in Loads
                   from pressure in Enum.GetValues<Pressure>()
                   from policy in Policies
                   from share in GpuShares
                   select new SchedulerCase(trace, load, pressure, policy, speeds, share)];
    }

    /// <summary>
    /// A smaller check beside the sweep: does swap's result depend on its space? LRU at the published speeds, every
    /// load and GPU size, with recompute to compare against. Its recompute and 4 GiB cases are the sweep's own.
    /// </summary>
    public static IReadOnlyList<SchedulerCase> SwapCases(IReadOnlyList<string> traces)
    {
        CheckTraces(traces);
        return [.. from trace in traces
                   from load in Loads
                   from share in GpuShares
                   from c in SwapSizesGiB.Select(gib => new SchedulerCase(trace, load, Pressure.Swap, "LRU", Speeds.Normal, share, gib))
                       .Prepend(new SchedulerCase(trace, load, Pressure.Recompute, "LRU", Speeds.Normal, share))
                   select c];
    }

    private static void CheckTraces(IReadOnlyList<string> traces)
    {
        ArgumentNullException.ThrowIfNull(traces);
        if (traces.Count == 0 || traces.Distinct().Count() != traces.Count)
            throw new ArgumentException("Give each trace once, and at least one.", nameof(traces));
    }

    /// <summary>The case a trace's base speed is found with for these speeds: recompute, LRU, the whole GPU.</summary>
    public static SchedulerCase Reference(string trace, Speeds speeds) =>
        new(trace, 1, Pressure.Recompute, "LRU", speeds, 1);

    /// <summary>The cost model with the one speed <paramref name="speeds"/> names halved or doubled; memory stays.</summary>
    public static CostModel Cost(Speeds speeds)
    {
        var hardware = speeds switch
        {
            Speeds.Normal => Gpu,
            Speeds.ComputeHalf => Gpu with { PeakTflops = Gpu.PeakTflops / 2 },
            Speeds.ComputeDouble => Gpu with { PeakTflops = Gpu.PeakTflops * 2 },
            Speeds.BandwidthHalf => Gpu with { MemoryBandwidthGBps = Gpu.MemoryBandwidthGBps / 2 },
            Speeds.BandwidthDouble => Gpu with { MemoryBandwidthGBps = Gpu.MemoryBandwidthGBps * 2 },
            Speeds.HostLinkHalf => Gpu with { HostLinkGBps = Gpu.HostLinkGBps / 2 },
            Speeds.HostLinkDouble => Gpu with { HostLinkGBps = Gpu.HostLinkGBps * 2 },
            _ => throw new ArgumentOutOfRangeException(nameof(speeds), speeds, "Unknown speeds."),
        };
        return new CostModel(Model, hardware);
    }

    /// <summary>A share of the KV blocks estimated to fit beside the weights, rounded down.</summary>
    public static int GpuBlocks(double share)
    {
        if (share is not (> 0 and <= 1))
            throw new ArgumentOutOfRangeException(nameof(share), share, "A share is above 0 and at most 1.");
        return (int)Math.Floor(share * new CostModel(Model, Gpu).KvBlocks(BlockSize));
    }

    /// <summary>V0's default swap space in blocks.</summary>
    public static int SwapBlocks => BlocksIn(SwapSpaceGiB);

    private static int BlocksIn(double gib) => (int)(gib * (1L << 30) / Model.KvBytesPerBlock(BlockSize));

    public static SchedulerOptions Options(Pressure pressure, double swapGiB = SwapSpaceGiB) => pressure == Pressure.Swap
        ? new SchedulerOptions(TokenBudget, MaxRunning, ChunkedPrefill, PreemptionMode.Swap, BlocksIn(swapGiB))
        : new SchedulerOptions(TokenBudget, MaxRunning, ChunkedPrefill, PreemptionMode.Recompute,
            chargeMovesDown: pressure == Pressure.CpuTierCharged);

    /// <summary>
    /// A fresh cache for the case. With a CPU tier it holds <see cref="SweepGrid.CpuMultiple"/> times the GPU, as in
    /// Part A's sweep, but with no disk below it: the cost model has one copy speed, the CPU to GPU link's, and
    /// charging disk loads at it would flatter the tier. A block pushed out of CPU memory is computed again.
    /// </summary>
    public static IGrowableBlockManager Cache(SchedulerCase c)
    {
        ArgumentNullException.ThrowIfNull(c);
        int blocks = GpuBlocks(c.GpuShare);
        IEvictionPolicy policy = c.Policy switch
        {
            "LRU" => new LruPolicy(),
            "ARC" => new ArcPolicy(blocks),
            "ARC-release" => new ArcPolicy(blocks, byRelease: true),
            _ => throw new ArgumentException($"Unknown policy {c.Policy}; the sweep runs {string.Join(", ", Policies)}.", nameof(c)),
        };
        return c.Pressure is Pressure.CpuTier or Pressure.CpuTierCharged
            ? new TieredCache(blocks, BlockSize, policy, blocks * SweepGrid.CpuMultiple, diskTier: false)
            : new PrefixCache(blocks, BlockSize, policy);
    }
}
