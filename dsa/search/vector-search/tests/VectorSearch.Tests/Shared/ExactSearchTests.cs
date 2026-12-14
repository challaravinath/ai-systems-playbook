using static VectorSearch.Tests.SevenPointExample;
using VectorSearch;

namespace VectorSearch.Tests;

public class ExactSearchTests
{
    // The seven-point example from the brief: A(1,1) B(2,1) C(1,2) G(4,4) D(8,8) E(9,8) F(8,9), ids 0..6 in that order.

    [Fact]
    public void SevenPointExampleNearestIsG()
    {
        var result = new ExactSearch(SevenPoints, Metric.SquaredL2).Search([5.5f, 5.5f], 1);
        Assert.Equal([new Neighbor(G, 4.5f)], result);
    }

    [Fact]
    public void SevenPointExampleFullOrderWithTies()
    {
        // Scores from (5.5, 5.5): G 4.5, D 12.5, E 18.5, F 18.5, B 32.5, C 32.5, A 40.5.
        // E and F tie, as do B and C; the lower id comes first.
        var result = new ExactSearch(SevenPoints, Metric.SquaredL2).Search([5.5f, 5.5f], 7);
        Assert.Equal(
            [new(G, 4.5f), new(D, 12.5f), new(E, 18.5f), new(F, 18.5f), new(B, 32.5f), new(C, 32.5f), new(A, 40.5f)],
            result);
    }

    [Fact]
    public void TieAtTheCutKeepsTheLowerId()
    {
        // k = 3 cuts between E and F, which tie at 18.5: E (id 5) stays, F (id 6) goes.
        var result = new ExactSearch(SevenPoints, Metric.SquaredL2).Search([5.5f, 5.5f], 3);
        Assert.Equal([G, D, E], result.Select(n => n.Id));
    }

    [Fact]
    public void DotRanksTheLargestProductFirst()
    {
        var set = new VectorSet([1, 0, 0, 1, 2, 0], 2); // (1,0) (0,1) (2,0)
        var result = new ExactSearch(set, Metric.Dot).Search([1, 0], 3);
        Assert.Equal([new Neighbor(2, -2f), new Neighbor(0, -1f), new Neighbor(1, -0f)], result);
    }

    [Fact]
    public void KLargerThanCountReturnsEverything()
    {
        var result = new ExactSearch(SevenPoints, Metric.SquaredL2).Search([0, 0], 100);
        Assert.Equal(7, result.Length);
    }

    [Fact]
    public void EmptySetReturnsNothing()
    {
        var empty = new VectorSet([], 3);
        Assert.Empty(new ExactSearch(empty, Metric.SquaredL2).Search([1, 2, 3], 5));
    }

    [Fact]
    public void BadInputsAreRejected()
    {
        var search = new ExactSearch(SevenPoints, Metric.SquaredL2);
        Assert.Throws<ArgumentOutOfRangeException>(() => search.Search([1, 1], 0));
        Assert.Throws<ArgumentException>(() => search.Search([1, 1, 1], 1));
        Assert.Throws<ArgumentException>(() => search.Search([float.NaN, 1], 1));
        Assert.Throws<ArgumentException>(() => search.Search([float.PositiveInfinity, 1], 1));
        Assert.Throws<ArgumentNullException>(() => new ExactSearch(null!, Metric.Dot));
        Assert.Throws<ArgumentOutOfRangeException>(() => new ExactSearch(SevenPoints, (Metric)99).Search([1, 1], 1));
    }

    [Fact]
    public void BadVectorSetsAreRejected()
    {
        Assert.Throws<ArgumentNullException>(() => new VectorSet(null!, 2));
        Assert.Throws<ArgumentOutOfRangeException>(() => new VectorSet([1, 2], 0));
        Assert.Throws<ArgumentException>(() => new VectorSet([1, 2, 3], 2));
        Assert.Throws<ArgumentException>(() => new VectorSet([1, float.NaN], 2));
        Assert.Throws<ArgumentOutOfRangeException>(() => { _ = SevenPoints[7]; });
        Assert.Throws<ArgumentOutOfRangeException>(() => { _ = SevenPoints[-1]; });
    }

    [Fact]
    public void OverflowingDotIsReportedNotRanked()
    {
        // Finite inputs whose dot product is +inf + -inf = NaN.
        var set = new VectorSet([3e38f, 3e38f], 2);
        var search = new ExactSearch(set, Metric.Dot);
        Assert.Throws<OverflowException>(() => search.Search([3e38f, -3e38f], 1));
    }

    [Fact]
    public void MatchesSortEverythingOracleOnIntegerData()
    {
        // Integer coordinates in a small range give many exact ties, and float sums are exact, so the
        // scalar oracle and the SIMD search must return exactly the same list.
        var rng = new Random(3);
        for (int trial = 0; trial < 200; trial++)
        {
            int d = rng.Next(1, 40);
            int n = rng.Next(0, 300);
            int k = rng.Next(1, n + 6);
            var metric = trial % 2 == 0 ? Metric.SquaredL2 : Metric.Dot;
            var set = new VectorSet(DistanceTests.Ints(rng, n * d, range: 3), d);
            var query = DistanceTests.Ints(rng, d, range: 3);

            var expected = Oracle(set, query, k, (a, b) => Distance.ScoreScalar(metric, a, b));
            Assert.Equal(expected, new ExactSearch(set, metric).Search(query, k));
        }
    }

    [Fact]
    public void MatchesSortEverythingOracleOnFloatData()
    {
        // With real floats the oracle uses the same SIMD score, so this checks the heap logic exactly.
        var rng = new Random(4);
        for (int trial = 0; trial < 200; trial++)
        {
            int d = rng.Next(1, 40);
            int n = rng.Next(0, 300);
            int k = rng.Next(1, n + 6);
            var metric = trial % 2 == 0 ? Metric.SquaredL2 : Metric.Dot;
            var set = new VectorSet(DistanceTests.Floats(rng, n * d), d);
            var query = DistanceTests.Floats(rng, d);

            var expected = Oracle(set, query, k, (a, b) => Distance.Score(metric, a, b));
            Assert.Equal(expected, new ExactSearch(set, metric).Search(query, k));
        }
    }

    [Fact]
    public void ResultIsSortedWithDistinctIds()
    {
        var rng = new Random(5);
        var set = new VectorSet(DistanceTests.Floats(rng, 500 * 16), 16);
        var result = new ExactSearch(set, Metric.SquaredL2).Search(DistanceTests.Floats(rng, 16), 50);
        Assert.Equal(50, result.Select(n => n.Id).Distinct().Count());
        for (int i = 1; i < result.Length; i++)
            Assert.True(ExactSearch.Nearer(result[i - 1], result[i]));
    }

    [Fact]
    public void ConcurrentSearchesMatchSequentialOnes()
    {
        var rng = new Random(6);
        var set = new VectorSet(DistanceTests.Floats(rng, 2000 * 32), 32);
        var search = new ExactSearch(set, Metric.Dot);
        var queries = Enumerable.Range(0, 64).Select(_ => DistanceTests.Floats(rng, 32)).ToArray();
        var sequential = queries.Select(q => search.Search(q, 10)).ToArray();
        var parallel = new Neighbor[queries.Length][];
        Parallel.For(0, queries.Length, i => parallel[i] = search.Search(queries[i], 10));
        Assert.Equal(sequential, parallel);
    }

    delegate float ScoreFn(ReadOnlySpan<float> a, ReadOnlySpan<float> b);

    /// <summary>
    /// Score every vector, sort all of them, take the first k. O(n log n), obviously right. It sorts with its own
    /// order (score, then id), not the comparator the search uses, so a wrong tie rule there can't hide here.
    /// </summary>
    static Neighbor[] Oracle(VectorSet set, float[] query, int k, ScoreFn score)
    {
        var all = new Neighbor[set.Count];
        for (int id = 0; id < set.Count; id++) all[id] = new Neighbor(id, score(query, set[id]));
        return all.OrderBy(x => x.Score).ThenBy(x => x.Id).Take(k).ToArray();
    }
}
