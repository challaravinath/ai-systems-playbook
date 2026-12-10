namespace VectorSearch.Experiments;

/// <summary>
/// How hard a dataset is for nearest-neighbour search, measured from exact distances only (no index, no timing).
/// For each of the first 1,000 queries:
///   relative contrast at k: mean distance to 1,000 random base vectors / distance to the k-th nearest.
///     Near 1 means the nearest are hardly nearer than anything else.
///   local intrinsic dimension (maximum-likelihood estimate over the 100 nearest):
///     LID = -1 / mean over i &lt; 100 of ln(d_i / d_100). Higher means the data around the query spreads
///     in more directions.
/// Distances are L2 (square roots of the squared L2 scores). Medians over the queries are printed.
/// </summary>
public static class DataDifficulty
{
    const int Queries = 1000, Nearest = 100, RandomSample = 1000;

    public static int Run(ExperimentSettings s)
    {
        var data = Dataset.Load(s, withLearn: false);
        var exact = new ExactSearch(data.Base, Metric.SquaredL2);
        int nq = Math.Min(Queries, data.Queries.Count);
        var rc1 = new double[nq]; var rc10 = new double[nq]; var lid = new double[nq];

        Parallel.For(0, nq, q =>
        {
            var query = data.Queries[q];
            var near = exact.Search(query, Nearest).Select(x => Math.Sqrt(x.Score)).ToArray();
            var rng = new Random(ExperimentSettings.Seed + q);
            double mean = 0;
            for (int i = 0; i < RandomSample; i++)
                mean += Math.Sqrt(Distance.SquaredL2(query, data.Base[rng.Next(data.Base.Count)]));
            mean /= RandomSample;
            rc1[q] = mean / near[0];
            rc10[q] = mean / near[9];
            double sum = 0; int used = 0;
            for (int i = 0; i < Nearest - 1; i++)
                if (near[i] > 0) { sum += Math.Log(near[i] / near[Nearest - 1]); used++; }
            lid[q] = -1.0 / (sum / used);
        });

        ChildRunner.Log($"difficulty {Dataset.Title(s)}: {nq} queries, medians: relative contrast at 1 = {Timing.Median(rc1):F2}, at 10 = {Timing.Median(rc10):F2}, local intrinsic dimension (100 nearest) = {Timing.Median(lid):F1}");
        return 0;
    }
}
