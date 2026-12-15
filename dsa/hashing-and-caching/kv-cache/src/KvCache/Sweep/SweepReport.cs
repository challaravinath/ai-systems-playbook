using System.Globalization;
using System.Text;

namespace KvCache.Sweep;

/// <summary>
/// Writes sweep rows out: a CSV with every count, for anyone who wants to check or plot the numbers, and a markdown
/// page with one table per trace and the checks' failures and findings.
/// <para>
/// In the tables, shares are of the ceiling: the hits an infinite cache would get on the requests that ran. "GPU hits"
/// are blocks found on the GPU; "GPU + CPU" adds the blocks loaded back from the CPU tier. Loads from disk are shown on
/// their own and not added in: the disk tier has no limit, so nearly every evicted block can be found there, and
/// counting it as reuse would make every tiered row look close to the ceiling.
/// </para>
/// </summary>
public static class SweepReport
{
    private static readonly CultureInfo Invariant = CultureInfo.InvariantCulture;

    public static string Csv(IEnumerable<SweepRow> rows)
    {
        ArgumentNullException.ThrowIfNull(rows);
        var sb = new StringBuilder();
        sb.Append("trace,gpu_blocks,policy,window,cpu_blocks,admitted,skipped,early_releases,looked_up,ceiling,gpu_hits,")
            .Append("loaded_from_cpu,loaded_from_disk,recomputed,moved_to_cpu,moved_to_disk,copies_dropped,evictions,peak_held\n");
        foreach (var r in rows)
        {
            var c = r.Case;
            sb.Append(string.Join(',', new object?[]
            {
                c.Trace, c.GpuBlocks, c.Policy.Label(), c.Window, c.CpuBlocks, r.Admitted, r.Skipped, r.EarlyReleases, r.LookedUp,
                r.Ceiling, r.GpuHits, r.LoadedFromCpu, r.LoadedFromDisk, r.Recomputed, r.MovedToCpu, r.MovedToDisk,
                r.CopiesDropped, r.Evictions, r.PeakHeld,
            }.Select(v => Convert.ToString(v, Invariant)))).Append('\n');
        }
        return sb.ToString();
    }

    /// <summary>part as a percent of whole, one decimal; "n/a" when whole is 0.</summary>
    public static string Percent(long part, long whole) =>
        whole == 0 ? "n/a" : (100.0 * part / whole).ToString("0.0", Invariant) + "%";

    public static string Markdown(IEnumerable<SweepRow> rows, IReadOnlyList<string> failures, IReadOnlyList<string> findings)
    {
        ArgumentNullException.ThrowIfNull(rows);
        ArgumentNullException.ThrowIfNull(failures);
        ArgumentNullException.ThrowIfNull(findings);
        var sb = new StringBuilder();

        foreach (var trace in rows.GroupBy(r => r.Case.Trace))
        {
            sb.Append("## ").Append(trace.Key).Append("\n\n");
            sb.Append("| GPU blocks | Window | Policy | CPU tier | GPU hits | of ceiling | From CPU | GPU + CPU of ceiling | From disk | Recomputed | Early releases | Skipped | Ceiling |\n");
            sb.Append("|---|---|---|---|---|---|---|---|---|---|---|---|---|\n");
            var ordered = trace.OrderBy(r => r.Case.GpuBlocks).ThenBy(r => r.Case.Window)
                .ThenBy(r => r.Case.CpuBlocks is null ? 0 : 1).ThenBy(r => r.Case.Policy);
            foreach (var r in ordered)
            {
                sb.Append(string.Create(Invariant,
                    $"| {r.Case.GpuBlocks} | {r.Case.Window} | {r.Case.Policy.Label()} | {(r.Case.CpuBlocks is { } cpu ? cpu.ToString(Invariant) : "off")} "
                    + $"| {r.GpuHits} | {Percent(r.GpuHits, r.Ceiling)} | {r.LoadedFromCpu} | {Percent(r.GpuHits + r.LoadedFromCpu, r.Ceiling)} | {r.LoadedFromDisk} "
                    + $"| {r.Recomputed} | {r.EarlyReleases} | {r.Skipped} | {r.Ceiling} |\n"));
            }
            sb.Append('\n');
        }

        AppendList(sb, "Failures", failures);
        AppendList(sb, "Findings", findings);
        return sb.ToString();
    }

    private static void AppendList(StringBuilder sb, string name, IReadOnlyList<string> items)
    {
        if (items.Count == 0)
        {
            sb.Append(name).Append(": none\n\n");
            return;
        }
        sb.Append(name).Append(":\n\n");
        foreach (var item in items)
            sb.Append("- ").Append(item).Append('\n');
        sb.Append('\n');
    }
}
