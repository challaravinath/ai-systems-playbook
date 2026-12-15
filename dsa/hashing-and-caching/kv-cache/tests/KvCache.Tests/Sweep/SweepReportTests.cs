using System.Globalization;
using KvCache.Sweep;

namespace KvCache.Tests.Sweep;

public class SweepReportTests
{
    private static SweepRow Row(string trace, Policy policy, long hits, long ceiling = 200, int? cpu = null, long fromCpu = 0, long fromDisk = 0, int window = 8) =>
        new(new SweepCase(trace, 10, policy, window, cpu), Admitted: 50, Skipped: 1, EarlyReleases: 2, LookedUp: 300,
            Ceiling: ceiling, GpuHits: hits, LoadedFromCpu: fromCpu, LoadedFromDisk: fromDisk, Recomputed: 7,
            MovedToCpu: 8, MovedToDisk: 9, CopiesDropped: 3, Evictions: 11, PeakHeld: 10);

    [Fact]
    public void Csv_has_a_header_and_one_line_per_row_with_every_count()
    {
        var csv = SweepReport.Csv([Row("conv", Policy.Lru, 40), Row("conv", Policy.Arc, 45, cpu: 40, fromCpu: 12, fromDisk: 3)]);

        var lines = csv.TrimEnd('\n').Split('\n');
        Assert.Equal(3, lines.Length);
        Assert.Equal("trace,gpu_blocks,policy,window,cpu_blocks,admitted,skipped,early_releases,looked_up,ceiling,gpu_hits,"
            + "loaded_from_cpu,loaded_from_disk,recomputed,moved_to_cpu,moved_to_disk,copies_dropped,evictions,peak_held", lines[0]);
        Assert.Equal("conv,10,LRU,8,,50,1,2,300,200,40,0,0,7,8,9,3,11,10", lines[1]);
        Assert.Equal("conv,10,ARC,8,40,50,1,2,300,200,45,12,3,7,8,9,3,11,10", lines[2]);
    }

    [Fact]
    public void Output_is_the_same_in_any_culture()
    {
        var rows = new[] { Row("conv", Policy.Lru, 50) };
        var before = CultureInfo.CurrentCulture;
        string csv, md;
        try
        {
            CultureInfo.CurrentCulture = new CultureInfo("de-DE");
            (csv, md) = (SweepReport.Csv(rows), SweepReport.Markdown(rows, [], []));
        }
        finally
        {
            CultureInfo.CurrentCulture = before;
        }

        Assert.Equal(SweepReport.Csv(rows), csv);
        Assert.Equal(SweepReport.Markdown(rows, [], []), md);
        Assert.Contains("25.0%", md);
    }

    [Fact]
    public void Share_of_the_ceiling_is_a_rounded_percent_and_safe_on_zero()
    {
        Assert.Equal("33.3%", SweepReport.Percent(1, 3));
        Assert.Equal("100.0%", SweepReport.Percent(5, 5));
        Assert.Equal("n/a", SweepReport.Percent(0, 0));
    }

    [Fact]
    public void Markdown_has_a_table_per_trace_with_gpu_and_cpu_reuse_against_the_ceiling_and_disk_apart()
    {
        var rows = new[]
        {
            Row("conv", Policy.Lru, 50),
            Row("conv", Policy.Lru, 50, cpu: 40, fromCpu: 30, fromDisk: 20),
            Row("tool", Policy.Belady, 150),
        };

        var md = SweepReport.Markdown(rows, failures: [], findings: []);

        Assert.Contains("## conv", md);
        Assert.Contains("## tool", md);
        Assert.Contains("| 10 | 8 | LRU | off | 50 | 25.0% | 0 | 25.0% | 0 | 7 |", md);
        Assert.Contains("| 10 | 8 | LRU | 40 | 50 | 25.0% | 30 | 40.0% | 20 | 7 |", md);
        Assert.Contains("| 10 | 8 | Belady | off | 150 | 75.0% | 0 | 75.0% | 0 | 7 |", md);
        Assert.True(md.IndexOf("## conv", StringComparison.Ordinal) < md.IndexOf("## tool", StringComparison.Ordinal));
    }

    [Fact]
    public void Markdown_lists_failures_and_findings_or_says_there_were_none()
    {
        var rows = new[] { Row("conv", Policy.Lru, 50) };

        var clean = SweepReport.Markdown(rows, failures: [], findings: []);
        var broken = SweepReport.Markdown(rows, failures: ["reuse above the ceiling"], findings: ["LRU beat Belady"]);

        Assert.Contains("Failures: none", clean);
        Assert.Contains("Findings: none", clean);
        Assert.Equal(2, clean.Split("Failures").Length);
        Assert.DoesNotContain("Failures:\n", clean);
        Assert.Contains("- reuse above the ceiling", broken);
        Assert.Contains("- LRU beat Belady", broken);
        Assert.DoesNotContain("Failures: none", broken);
    }

    [Fact]
    public void Rows_are_sorted_by_gpu_size_then_window_then_tiers_then_policy()
    {
        var rows = new[]
        {
            Row("conv", Policy.Arc, 1, window: 32),
            Row("conv", Policy.Lru, 2, window: 8, cpu: 40),
            Row("conv", Policy.Belady, 3, window: 8),
            Row("conv", Policy.Lru, 4, window: 8),
        };

        var md = SweepReport.Markdown(rows, [], []);

        int Where(string cells) => md.IndexOf(cells, StringComparison.Ordinal);
        Assert.True(Where("| 8 | LRU | off") < Where("| 8 | Belady | off"));
        Assert.True(Where("| 8 | Belady | off") < Where("| 8 | LRU | 40"));
        Assert.True(Where("| 8 | LRU | 40") < Where("| 32 | ARC | off"));
    }
}
