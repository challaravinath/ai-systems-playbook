using KvCache.Blocks;
using KvCache.Scheduling;
using KvCache.Tiers;
using KvCache.Traces;

namespace KvCache.Sweep;

/// <summary>
/// Runs the Part B sweep. For each trace and <see cref="Speeds"/> it first finds the base speed, with the grid's
/// reference case and <see cref="BaseSpeed"/>'s rule, searching from <see cref="SlowestSpeed"/> to
/// <see cref="FastestSpeed"/>; then it runs every case at its base speed times its load, each on a fresh cache.
/// All base speeds are found before any case runs, so a trace the rule can't fit fails the sweep at its start.
/// Before those, each trace's control run (<see cref="SchedulerChecks.Control"/>) must match Part A; and each row must
/// keep <see cref="SchedulerChecks.Problems"/>'s rules, checked after the row is handed out so it is kept as evidence.
/// A broken rule stops the sweep.
/// </summary>
public static class SchedulerSweep
{
    public const double SlowestSpeed = 0.001;
    public const double FastestSpeed = 1000;

    /// <summary>The fastest speed at which the reference case for these speeds keeps up with the trace.</summary>
    public static double BaseSpeedFor(IReadOnlyList<TraceRequest> trace, string name, Speeds speeds)
    {
        ArgumentNullException.ThrowIfNull(trace);
        var reference = SchedulerGrid.Reference(name, speeds);
        return BaseSpeed.Find(
            speed => BaseSpeed.KeepsUp(Replay(reference, trace, speed).Run.Requests),
            SlowestSpeed, FastestSpeed);
    }

    /// <summary>Runs one case at <paramref name="baseSpeed"/> times its load.</summary>
    public static SchedulerRow RunCase(SchedulerCase c, IReadOnlyList<TraceRequest> trace, double baseSpeed)
    {
        ArgumentNullException.ThrowIfNull(c);
        ArgumentNullException.ThrowIfNull(trace);
        double speed = baseSpeed * c.Load;
        var (cache, run) = Replay(c, trace, speed);
        return Row(c, cache.Capacity, baseSpeed, speed, run, BaseSpeed.WaitGrowth(run.Requests), cache.Stats,
            (cache as TieredCache)?.Tiers ?? new TierStats());
    }

    /// <summary>Puts one run's numbers into a row, each in its own column.</summary>
    internal static SchedulerRow Row(
        SchedulerCase c, int gpuBlocks, double baseSpeed, double speed, SchedulerRun run, double waitGrowth, CacheStats stats, TierStats tiers)
    {
        var m = run.Metrics;
        return new SchedulerRow(
            c,
            gpuBlocks,
            baseSpeed,
            speed,
            run.Requests.Count,
            run.SkippedForBlocks,
            run.SkippedForBudget,
            m.Completed,
            m.DurationMs,
            m.RequestsPerSecond,
            m.OutputTokensPerSecond,
            m.TtftMs.Mean,
            m.TtftMs.Median,
            m.TtftMs.Percentiles[0].Value,
            m.TpotMs.Mean,
            m.TpotMs.Percentiles[0].Value,
            m.ItlMs.Percentiles[0].Value,
            m.E2eMs.Mean,
            m.E2eMs.Percentiles[0].Value,
            waitGrowth,
            m.Preemptions,
            m.SwappedOut,
            m.SwappedIn,
            m.BlocksCopied,
            m.RecomputedTokens,
            run.Requests.Sum(r => (long)(r.FoundAtFirstStart ?? 0)),
            stats.HitBlocks,
            stats.MissBlocks,
            stats.Evictions,
            stats.PeakHeld,
            tiers.LoadedFromCpu,
            tiers.LoadedFromDisk,
            tiers.MovedToCpu,
            tiers.CopiesDropped);
    }

    /// <summary>
    /// Runs every case, finding each trace's base speed for each <see cref="Speeds"/> once, and hands each row to
    /// <paramref name="onRow"/> as it is done, so a long sweep can be written out as it goes.
    /// </summary>
    public static IReadOnlyList<SchedulerRow> Run(
        IReadOnlyDictionary<string, IReadOnlyList<TraceRequest>> traces, IReadOnlyList<SchedulerCase> cases, Action<SchedulerRow>? onRow = null)
    {
        ArgumentNullException.ThrowIfNull(traces);
        ArgumentNullException.ThrowIfNull(cases);
        foreach (var c in cases)
            if (!traces.ContainsKey(c.Trace))
                throw new ArgumentException($"No trace named {c.Trace}.", nameof(cases));

        foreach (string name in cases.Select(c => c.Trace).Distinct())
        {
            var problems = SchedulerChecks.ControlProblems(name, SchedulerChecks.Control(traces[name]));
            if (problems.Count > 0)
                throw new InvalidOperationException(string.Join(Environment.NewLine, problems));
        }

        var baseSpeeds = new Dictionary<(string, Speeds), double>();
        foreach (var c in cases)
            if (!baseSpeeds.ContainsKey((c.Trace, c.Speeds)))
                baseSpeeds[(c.Trace, c.Speeds)] = BaseSpeedFor(traces[c.Trace], c.Trace, c.Speeds);

        var rows = new List<SchedulerRow>();
        foreach (var c in cases)
        {
            var row = RunCase(c, traces[c.Trace], baseSpeeds[(c.Trace, c.Speeds)]);
            rows.Add(row);
            onRow?.Invoke(row);
            var broken = SchedulerChecks.Problems(row);
            if (broken.Count > 0)
                throw new InvalidOperationException(string.Join(Environment.NewLine, broken));
        }
        return rows;
    }

    private static (IGrowableBlockManager Cache, SchedulerRun Run) Replay(SchedulerCase c, IReadOnlyList<TraceRequest> trace, double speed)
    {
        var cache = SchedulerGrid.Cache(c);
        var run = SchedulerReplay.Run(cache, SchedulerGrid.Cost(c.Speeds), SchedulerGrid.Options(c.Pressure), trace, speed);
        return (cache, run);
    }
}
