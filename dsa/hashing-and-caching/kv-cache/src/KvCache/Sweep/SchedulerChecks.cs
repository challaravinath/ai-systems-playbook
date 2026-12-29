using KvCache.Blocks;
using KvCache.Eviction;
using KvCache.Scheduling;
using KvCache.Traces;

namespace KvCache.Sweep;

/// <summary>The control run's counts: the scheduler's GPU hits, Part A's bound, and the tokens first starts found.</summary>
public sealed record ControlRun(long Hits, long Bound, long FoundAtFirstStart, long Evictions);

/// <summary>
/// Rules every Part B sweep run must keep. A broken rule means the harness is wrong, not that a policy did badly, so
/// the sweep stops on one. Each problem names the case and the rule.
/// </summary>
public static class SchedulerChecks
{
    /// <summary>The rules one row broke; none for a sound run.</summary>
    public static IReadOnlyList<string> Problems(SchedulerRow row)
    {
        ArgumentNullException.ThrowIfNull(row);
        var problems = new List<string>();
        void Add(string rule, string detail) => problems.Add($"{row.Case}: {rule} rule broken, {detail}.");

        // Nothing cancels in a sweep run, so every request finishes.
        if (row.Completed != row.Requests)
            Add("finished", $"{row.Completed} of {row.Requests} requests finished");
        // Chunked prefill is on, so the budget skips nothing, and the longest request in either Mooncake trace needs 248
        // blocks of 512 (a 126,195-token prompt), under the 476 of the smallest GPU. A new trace with longer requests
        // would stop here: then the rule is about the data, and the GPU sizes need a look.
        if (row.SkippedForBlocks != 0 || row.SkippedForBudget != 0)
            Add("skipped", $"{row.SkippedForBlocks} skipped for blocks and {row.SkippedForBudget} for the budget");
        // Only swap runs swap. Every request swapped out comes back to finish, and each swap is a pre-emption.
        if (row.Case.Pressure != Pressure.Swap ? row.SwappedOut != 0 || row.SwappedIn != 0
                : row.SwappedIn != row.SwappedOut || row.SwappedOut > row.Preemptions)
            Add("swap", $"{row.SwappedOut} out, {row.SwappedIn} in, {row.Preemptions} pre-emptions");
        if (row.PeakHeld > row.GpuBlocks)
            Add("held", $"{row.PeakHeld} blocks held at most on a GPU of {row.GpuBlocks}");
        if (row.Preemptions == 0 && row.RecomputedTokens != 0)
            Add("recomputed", $"{row.RecomputedTokens} tokens recomputed with no pre-emption");
        if (row.Case.Pressure is not (Pressure.CpuTier or Pressure.CpuTierCharged)
            && (row.LoadedFromCpu != 0 || row.MovedToCpu != 0 || row.DroppedFromCpu != 0 || row.CopiesDropped != 0))
            Add("tier", "lower-tier traffic without a CPU tier");
        // A block reaches CPU memory only from the GPU, and each time it does it is loaded back or pushed out at most
        // once. Dropped copies are left out: some never reached the CPU.
        else if (row.LoadedFromCpu + row.DroppedFromCpu > row.MovedToCpu)
            Add("moved", $"{row.LoadedFromCpu} loaded and {row.DroppedFromCpu} pushed out of the {row.MovedToCpu} moved to the CPU");
        // What the clock was charged for. How many blocks a swap copies depends on what the GPU still held, so a swap
        // run is only checked for copies with no swaps.
        long copies = row.Case.Pressure switch
        {
            Pressure.CpuTier => row.LoadedFromCpu,
            Pressure.CpuTierCharged => row.LoadedFromCpu + row.MovedToCpu,
            _ => 0,
        };
        if (row.BlocksCopied != copies && (row.Case.Pressure != Pressure.Swap || row.SwappedOut == 0))
            Add("copied", $"{row.BlocksCopied} blocks charged as copies against {copies} moved");
        // First starts find blocks on the GPU or in CPU memory. Every block they found was a GPU hit or a load; returns
        // after a pre-emption can add more of both, so with no pre-emption the two are equal.
        long ceiling = (row.HitBlocks + row.LoadedFromCpu) * SchedulerGrid.BlockSize;
        if (row.FoundAtFirstStart > ceiling || (row.Preemptions == 0 && row.FoundAtFirstStart != ceiling))
            Add("found", $"{row.FoundAtFirstStart} tokens found at first starts against {ceiling} in hits and loads");
        // The base speed is where the reference case keeps up, so at load 1 it must.
        if (row.Case == SchedulerGrid.Reference(row.Case.Trace, row.Case.Speeds) && !(row.TtftGrowth <= BaseSpeed.MaxTtftGrowth))
            Add("keeps up", $"the reference case's median request waited {row.TtftGrowth:0.###} times its queue-free wait at its base speed");
        return problems;
    }

    /// <summary>
    /// Runs the trace with the sweep's own scheduler settings (recompute, so lookups take the same keys as the sweep's
    /// cases) on a GPU with room for every request's blocks, so nothing is evicted or pre-empted: the scheduler's hits
    /// must equal Part A's bound (DECISIONS 12.33, F1), and every hit is a first start's. A control for the harness on
    /// the real trace, before any timed case; times play no part. The equality needs no prompt repeated whole that ends
    /// on a block: vLLM then computes the last block again, one hit below the bound (a test shows it). Both real traces
    /// meet it.
    /// </summary>
    public static ControlRun Control(IReadOnlyList<TraceRequest> trace)
    {
        ArgumentNullException.ThrowIfNull(trace);
        int room = SweepGrid.RoomForAll(trace, SchedulerGrid.BlockSize);
        var cache = new PrefixCache(room, SchedulerGrid.BlockSize, new LruPolicy());
        var run = SchedulerReplay.Run(cache, SchedulerGrid.Cost(Speeds.Normal), SchedulerGrid.Options(Pressure.Recompute), trace);
        return new ControlRun(cache.Stats.HitBlocks, PrefixBound.Hits(trace),
            run.Requests.Sum(r => (long)(r.FoundAtFirstStart ?? 0)), cache.Stats.Evictions);
    }

    /// <summary>What a control run got wrong; nothing if it matched.</summary>
    public static IReadOnlyList<string> ControlProblems(string trace, ControlRun control)
    {
        ArgumentNullException.ThrowIfNull(control);
        var problems = new List<string>();
        if (control.Evictions != 0)
            problems.Add($"{trace} control: {control.Evictions} evictions on a GPU with room for every block.");
        else if (control.Hits != control.Bound)
            problems.Add($"{trace} control: {control.Hits} hits with nothing evicted, against Part A's bound of {control.Bound}.");
        else if (control.FoundAtFirstStart != control.Hits * SchedulerGrid.BlockSize)
            problems.Add($"{trace} control: {control.FoundAtFirstStart} tokens found at first start, against {control.Hits} hit blocks.");
        return problems;
    }
}
