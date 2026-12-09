namespace VectorSearch.Experiments;

/// <summary>
/// Exact search on the same data: the recall reference (1.0 by definition, checked) and the time every index
/// is compared with. Written to parts/exact.csv as recall, mean ms, spread.
/// </summary>
public static class ExactBaseline
{
    public const string FileName = "exact.csv";

    public static int Run(ExperimentSettings s)
    {
        var data = SiftData.Load(s, withLearn: false);
        var exact = new ExactSearch(data.Base, Metric.SquaredL2);
        var runs = Timing.RepeatPinned(q => exact.Search(data.Queries[q], ExperimentSettings.K), s.TimedQueries);
        var means = runs.Select(r => r.Mean).ToArray();
        var perQuery = new double[data.Queries.Count];
        Parallel.For(0, data.Queries.Count, q =>
            perQuery[q] = Recall.AtK(exact.Search(data.Queries[q], ExperimentSettings.K), data.Truth[q], ExperimentSettings.K));
        File.WriteAllText(Path.Combine(s.PartsDir, FileName),
            $"recall_at_10,ms,spread\n{perQuery.Average():F4},{Timing.Median(means):F4},{Timing.Spread(means):F4}\n");
        ChildRunner.Log($"exact: {Timing.Median(means):F3} ms (spread {Timing.Spread(means):P1}), recall {perQuery.Average():F4}");
        return 0;
    }

    /// <summary>(recall, mean ms, spread) from the file <see cref="Run"/> wrote.</summary>
    public static (double Recall, double Ms, double Spread) Read(ExperimentSettings s)
    {
        var row = File.ReadAllLines(Path.Combine(s.PartsDir, FileName))[1].Split(',');
        return (double.Parse(row[0]), double.Parse(row[1]), double.Parse(row[2]));
    }
}
