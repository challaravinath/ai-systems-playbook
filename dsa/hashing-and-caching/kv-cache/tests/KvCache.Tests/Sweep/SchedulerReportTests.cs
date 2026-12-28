using System.Globalization;
using KvCache.Sweep;

namespace KvCache.Tests.Sweep;

public class SchedulerReportTests
{
    private static SchedulerRow Row(SchedulerCase c) => new(
        c, 714, 0.17389, 0.34778, 12031, 1, 2, 12030, 1.5e7, 0.8, 270.25, 1234.5, 900.125, 8000, 40.5, 90, 120.75, 5000, 9000,
        1.25, 77, 4, 3, 192, 4096, 52_000_000, 100_000, 30_000, 25_000, 713, 5, 6, 7, 8);

    private static readonly SchedulerCase Case = new("conversation", 2, Pressure.Swap, "ARC", Speeds.HostLinkHalf, 0.75);

    [Fact]
    public void A_line_has_a_value_for_every_header_column()
    {
        var header = SchedulerReport.Header.Split(',');
        var line = SchedulerReport.Line(Row(Case)).Split(',');

        Assert.Equal(header.Length, line.Length);
        Assert.Equal(header.Length, header.Distinct().Count());
        Assert.Equal(["trace", "load", "pressure", "policy", "speeds", "gpu_share"], header.Take(6));
        Assert.Equal(["conversation", "2", "Swap", "ARC", "HostLinkHalf", "0.75"], line.Take(6));
    }

    [Fact]
    public void Each_value_sits_under_its_name()
    {
        var header = SchedulerReport.Header.Split(',');
        var line = SchedulerReport.Line(Row(Case)).Split(',');
        string At(string name) => line[Array.IndexOf(header, name)];

        Assert.Equal(("714", "0.17389", "0.34778"), (At("gpu_blocks"), At("base_speed"), At("speed")));
        Assert.Equal("64", At("swap_blocks"));
        Assert.Equal(("12031", "1", "2", "12030"), (At("requests"), At("skipped_for_blocks"), At("skipped_for_budget"), At("completed")));
        Assert.Equal(("15000000", "0.8", "270.25"), (At("duration_ms"), At("requests_per_s"), At("output_tokens_per_s")));
        Assert.Equal(("1234.5", "900.125", "8000"), (At("ttft_mean_ms"), At("ttft_median_ms"), At("ttft_p99_ms")));
        Assert.Equal(("40.5", "90", "120.75"), (At("tpot_mean_ms"), At("tpot_p99_ms"), At("itl_p99_ms")));
        Assert.Equal(("5000", "9000", "1.25"), (At("e2e_mean_ms"), At("e2e_p99_ms"), At("ttft_growth")));
        Assert.Equal(("77", "4", "3", "192", "4096"), (At("preemptions"), At("swapped_out"), At("swapped_in"), At("blocks_copied"), At("recomputed_tokens")));
        Assert.Equal(("52000000", "100000", "30000", "25000", "713"),
            (At("found_at_first_start"), At("hit_blocks"), At("miss_blocks"), At("evictions"), At("peak_held")));
        Assert.Equal(["5", "6", "7", "8"],
            new[] { At("loaded_from_cpu"), At("moved_to_cpu"), At("dropped_from_cpu"), At("copies_dropped") });
    }

    [Theory]
    [InlineData(Pressure.Swap, 16, "256")]
    [InlineData(Pressure.Recompute, 4, "0")]
    [InlineData(Pressure.CpuTier, 4, "0")]
    public void Swap_blocks_are_the_runs_own_and_0_without_swap(Pressure pressure, double gib, string blocks)
    {
        var line = SchedulerReport.Line(Row(Case with { Pressure = pressure, SwapGiB = gib })).Split(',');

        Assert.Equal(blocks, line[Array.IndexOf(SchedulerReport.Header.Split(','), "swap_blocks")]);
    }

    [Fact]
    public void Numbers_are_written_the_same_in_any_culture()
    {
        var before = CultureInfo.CurrentCulture;
        try
        {
            CultureInfo.CurrentCulture = new CultureInfo("de-DE");
            Assert.Contains(",0.75,", SchedulerReport.Line(Row(Case)));
            Assert.Contains(",1234.5,", SchedulerReport.Line(Row(Case)));
        }
        finally
        {
            CultureInfo.CurrentCulture = before;
        }
    }

    [Fact]
    public void Doubles_round_trip_exactly()
    {
        var row = Row(Case) with { TtftMeanMs = 1.0 / 3, BaseSpeed = 0.1 + 0.2 };
        var header = SchedulerReport.Header.Split(',');
        var line = SchedulerReport.Line(row).Split(',');

        Assert.Equal(1.0 / 3, double.Parse(line[Array.IndexOf(header, "ttft_mean_ms")], CultureInfo.InvariantCulture));
        Assert.Equal(0.1 + 0.2, double.Parse(line[Array.IndexOf(header, "base_speed")], CultureInfo.InvariantCulture));
    }

    [Fact]
    public void A_csv_is_the_header_and_a_line_per_row_in_order()
    {
        var first = Row(Case);
        var second = Row(Case with { Load = 4 });

        Assert.Equal($"{SchedulerReport.Header}\n{SchedulerReport.Line(first)}\n{SchedulerReport.Line(second)}\n",
            SchedulerReport.Csv([first, second]));
    }

    [Fact]
    public void A_name_with_a_comma_or_a_newline_is_refused()
    {
        Assert.Throws<ArgumentException>(() => SchedulerReport.Line(Row(Case with { Trace = "a,b" })));
        Assert.Throws<ArgumentException>(() => SchedulerReport.Line(Row(Case with { Trace = "a\nb" })));
    }
}
