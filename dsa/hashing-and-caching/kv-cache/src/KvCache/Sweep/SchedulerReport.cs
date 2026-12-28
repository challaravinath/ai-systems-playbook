using System.Globalization;

namespace KvCache.Sweep;

/// <summary>
/// The Part B sweep's CSV: one line per run. Numbers are invariant culture, doubles in their shortest exact form
/// ("R"), so they read back exactly.
/// </summary>
public static class SchedulerReport
{
    private static readonly (string Name, Func<SchedulerRow, object> Value)[] Columns =
    [
        ("trace", r => r.Case.Trace),
        ("load", r => r.Case.Load),
        ("pressure", r => r.Case.Pressure),
        ("policy", r => r.Case.Policy),
        ("speeds", r => r.Case.Speeds),
        ("gpu_share", r => r.Case.GpuShare),
        ("gpu_blocks", r => r.GpuBlocks),
        ("swap_blocks", r => SchedulerGrid.Options(r.Case.Pressure, r.Case.SwapGiB).SwapBlocks),
        ("base_speed", r => r.BaseSpeed),
        ("speed", r => r.Speed),
        ("requests", r => r.Requests),
        ("skipped_for_blocks", r => r.SkippedForBlocks),
        ("skipped_for_budget", r => r.SkippedForBudget),
        ("completed", r => r.Completed),
        ("duration_ms", r => r.DurationMs),
        ("requests_per_s", r => r.RequestsPerSecond),
        ("output_tokens_per_s", r => r.OutputTokensPerSecond),
        ("ttft_mean_ms", r => r.TtftMeanMs),
        ("ttft_median_ms", r => r.TtftMedianMs),
        ("ttft_p99_ms", r => r.TtftP99Ms),
        ("tpot_mean_ms", r => r.TpotMeanMs),
        ("tpot_p99_ms", r => r.TpotP99Ms),
        ("itl_p99_ms", r => r.ItlP99Ms),
        ("e2e_mean_ms", r => r.E2eMeanMs),
        ("e2e_p99_ms", r => r.E2eP99Ms),
        ("ttft_growth", r => r.TtftGrowth),
        ("preemptions", r => r.Preemptions),
        ("swapped_out", r => r.SwappedOut),
        ("swapped_in", r => r.SwappedIn),
        ("blocks_copied", r => r.BlocksCopied),
        ("recomputed_tokens", r => r.RecomputedTokens),
        ("found_at_first_start", r => r.FoundAtFirstStart),
        ("hit_blocks", r => r.HitBlocks),
        ("miss_blocks", r => r.MissBlocks),
        ("evictions", r => r.Evictions),
        ("peak_held", r => r.PeakHeld),
        ("loaded_from_cpu", r => r.LoadedFromCpu),
        ("moved_to_cpu", r => r.MovedToCpu),
        ("dropped_from_cpu", r => r.DroppedFromCpu),
        ("copies_dropped", r => r.CopiesDropped),
    ];

    public static string Header { get; } = string.Join(',', Columns.Select(c => c.Name));

    /// <summary>One row's line, without its newline.</summary>
    public static string Line(SchedulerRow row)
    {
        ArgumentNullException.ThrowIfNull(row);
        return string.Join(',', Columns.Select(c => Format(c.Value(row))));
    }

    /// <summary>The header and one line per row, in the order given, each ended by a newline.</summary>
    public static string Csv(IEnumerable<SchedulerRow> rows)
    {
        ArgumentNullException.ThrowIfNull(rows);
        return string.Concat(rows.Select(Line).Prepend(Header).Select(l => l + "\n"));
    }

    private static string Format(object value) => value switch
    {
        double d => d.ToString("R", CultureInfo.InvariantCulture),
        string s when s.Contains(',') || s.Contains('\n') => throw new ArgumentException($"A value can't hold a comma or a newline: {s}"),
        _ => Convert.ToString(value, CultureInfo.InvariantCulture)!,
    };
}
