namespace KvCache.Sweep;

/// <summary>
/// The pass/fail checks run over every sweep, and the one comparison that is reported instead of enforced.
/// <para>
/// Failures (any one means the results can't be trusted):
/// <list type="bullet">
/// <item>Hits, plus loads from lower tiers, above the ceiling. No cache can reuse a block no earlier request had.</item>
/// <item>A cache that evicted nothing but didn't reach the ceiling. With nothing evicted it holds every key seen.</item>
/// <item>The same case twice, or LRU or ARC rows with no Belady row to compare against.</item>
/// </list>
/// </para>
/// <para>
/// Findings (reported, not failures): LRU or ARC with more GPU hits than Belady on the same trace, GPU size and
/// window, without tiers. Belady matched a brute-force search on all 300 small chained-key workloads in
/// OptimalityTests, but it is not proven best here: when keys aren't chained (a key can appear without its parent)
/// LRU or ARC can beat it (OptimalityTests.With_unchained_keys_ARC_can_beat_Belady). So a beat is something to look
/// at, not a broken rule.
/// </para>
/// </summary>
public static class SweepChecks
{
    public static (IReadOnlyList<string> Failures, IReadOnlyList<string> Findings) Check(IEnumerable<SweepRow> rows)
    {
        ArgumentNullException.ThrowIfNull(rows);
        var all = rows.ToList();
        var failures = new List<string>();
        var findings = new List<string>();

        foreach (var repeat in all.GroupBy(r => r.Case).Where(g => g.Count() > 1))
            failures.Add($"{repeat.Key}: {repeat.Count()} rows for one case.");

        foreach (var row in all)
        {
            long reused = row.GpuHits + row.LoadedFromCpu + row.LoadedFromDisk;
            if (reused > row.Ceiling)
                failures.Add($"{row.Case}: {reused} blocks reused, above the ceiling of {row.Ceiling}.");
            else if (row.Evictions == 0 && reused != row.Ceiling)
                failures.Add($"{row.Case}: nothing evicted, but {reused} blocks reused against a ceiling of {row.Ceiling}.");
        }

        var gpuOnly = all.Where(r => r.Case.CpuBlocks is null);
        foreach (var group in gpuOnly.GroupBy(r => (r.Case.Trace, r.Case.GpuBlocks, r.Case.Window)))
        {
            var (trace, gpu, window) = group.Key;
            if (group.FirstOrDefault(r => r.Case.Policy == Policy.Belady) is not { } belady)
            {
                failures.Add($"{trace}, {gpu} GPU blocks, window {window}: no Belady row to compare against.");
                continue;
            }
            foreach (var row in group.Where(r => r.Case.Policy != Policy.Belady && r.GpuHits > belady.GpuHits))
                findings.Add($"{row.Case.Policy.Label()} beat Belady on {trace} at {gpu} GPU blocks, window {window}: {row.GpuHits} against {belady.GpuHits} hit blocks.");
        }

        return (failures, findings);
    }
}
