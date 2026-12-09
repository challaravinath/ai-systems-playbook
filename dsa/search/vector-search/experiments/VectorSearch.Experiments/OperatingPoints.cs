using System.Globalization;

namespace VectorSearch.Experiments;

/// <summary>One setting of one index, as a sweep measured it.</summary>
/// <param name="Setting">"nlist 1024, nprobe 16" or "M 16, efC 100, efSearch 64".</param>
/// <param name="Work">Distances computed per query: vectors scanned for IVF (plus its nlist centroid distances), graph distances for HNSW.</param>
public sealed record OperatingPoint(string Index, string Setting, double Recall, double Work, double MeanMs)
{
    /// <summary>The IVF settings, for rebuilding: nlist, nprobe.</summary>
    public (int Nlist, int Nprobe) Ivf { get; init; }

    /// <summary>The HNSW settings, for rebuilding: M, efConstruction, efSearch.</summary>
    public (int M, int EfC, int EfSearch) Hnsw { get; init; }
}

/// <summary>
/// Picks, for a target recall, the setting each index needs: of the rows whose recall@10 reaches the target, the
/// one with the lowest mean time in its sweep. Our rule, stated in the report. IVF rows whose time failed the
/// sweep's checks (time_status not "ok") are skipped, so a pick never rests on a number the sweep did not trust.
/// </summary>
public static class OperatingPoints
{
    public static readonly double[] Targets = [0.95, 0.98];

    /// <summary>Rows of results{suffix}.csv (IVF sweep); <paramref name="baseCount"/> turns share scanned into vectors.</summary>
    public static IReadOnlyList<OperatingPoint> ReadIvf(IEnumerable<string> csvLines, int baseCount) =>
        Rows(csvLines).Where(r => r["time_status"] == "ok").Select(r =>
        {
            int nlist = Int(r["nlist"]), nprobe = Int(r["nprobe"]);
            double scanned = Num(r["scanned_pct"]) / 100 * baseCount;
            return new OperatingPoint("IVF", $"nlist {nlist}, nprobe {nprobe}", Num(r["recall_at_10"]), nlist + scanned, Num(r["ms_contiguous"]))
            { Ivf = (nlist, nprobe) };
        }).ToList();

    /// <summary>Rows of results-hnsw{suffix}.csv (HNSW sweep).</summary>
    public static IReadOnlyList<OperatingPoint> ReadHnsw(IEnumerable<string> csvLines) =>
        Rows(csvLines).Select(r =>
        {
            int m = Int(r["m"]), efc = Int(r["ef_construction"]), ef = Int(r["ef_search"]);
            return new OperatingPoint("HNSW", $"M {m}, efC {efc}, efSearch {ef}", Num(r["recall_at_10"]), Num(r["distances_per_query"]), Num(r["ms_mean"]))
            { Hnsw = (m, efc, ef) };
        }).ToList();

    /// <summary>The fastest point reaching <paramref name="target"/>, or null if none does.</summary>
    public static OperatingPoint? Fastest(IEnumerable<OperatingPoint> points, double target) =>
        points.Where(p => p.Recall >= target).OrderBy(p => p.MeanMs).ThenBy(p => p.Work).FirstOrDefault();

    static IEnumerable<Dictionary<string, string>> Rows(IEnumerable<string> csvLines)
    {
        using var lines = csvLines.GetEnumerator();
        if (!lines.MoveNext()) yield break;
        var header = lines.Current.Split(',');
        while (lines.MoveNext())
        {
            if (string.IsNullOrWhiteSpace(lines.Current)) continue;
            var cells = lines.Current.Split(',');
            if (cells.Length != header.Length) throw new FormatException($"Row has {cells.Length} cells, header has {header.Length}: \"{lines.Current}\".");
            yield return header.Zip(cells).ToDictionary(p => p.First, p => p.Second);
        }
    }

    static int Int(string s) => int.Parse(s, CultureInfo.InvariantCulture);
    static double Num(string s) => double.Parse(s, CultureInfo.InvariantCulture);
}
