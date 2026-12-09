namespace VectorSearch.Experiments;

/// <summary>The true k nearest ids of every query, by exact search (squared L2). Used when the shipped answer key does not fit the data.</summary>
public static class AnswerKey
{
    public static IdRows Compute(VectorSet data, VectorSet queries, int k)
    {
        ArgumentNullException.ThrowIfNull(data);
        ArgumentNullException.ThrowIfNull(queries);
        if (k < 1 || k > data.Count) throw new ArgumentOutOfRangeException(nameof(k), k, $"Must be in [1, {data.Count}].");
        var exact = new ExactSearch(data, Metric.SquaredL2);
        var ids = new int[queries.Count * k];
        Parallel.For(0, queries.Count, q =>
        {
            var found = exact.Search(queries[q], k);
            for (int i = 0; i < k; i++) ids[q * k + i] = found[i].Id;
        });
        return new IdRows(ids, k);
    }
}
