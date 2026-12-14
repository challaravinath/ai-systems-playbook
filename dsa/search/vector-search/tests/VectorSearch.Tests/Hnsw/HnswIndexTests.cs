using static VectorSearch.Tests.SevenPointExample;
namespace VectorSearch.Tests.Hnsw;

// Recall bounds below sit under what this code measured on 2026-12-09 (3 seeds each),
// with room for small changes. They catch a broken index, not a 1% drift.
public class HnswIndexTests
{

    [Fact]
    public void On_the_seven_point_example_it_finds_G_then_D_then_E()
    {
        var index = HnswIndex.Build(SevenPoints, Metric.SquaredL2, m: 2, efConstruction: 4, seed: 1);
        var result = index.Search([5.5f, 5.5f], 3);
        Assert.Equal([new Neighbor(G, 4.5f), new Neighbor(D, 12.5f), new Neighbor(E, 18.5f)], result);   // F ties E, loses on id
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void Uniform_data_recall_at_10_is_high_and_grows_with_ef(int seed)
    {
        // Measured (heuristic, the default): ef 10 0.785-0.806, ef 64 0.995-0.998, about 151 / 506 distances.
        // Simple selection gave 0.785-0.791 and 0.988-0.992 with about 153 / 490.
        var data = TestData.Uniform(2000, 16, seed);
        var queries = TestData.Uniform(200, 16, seed + 100);
        var index = HnswIndex.Build(data, Metric.SquaredL2, m: 8, efConstruction: 100, seed);

        var (r10, d10) = TestData.Measure(index, data, queries, 10, ef: 10);
        var (r64, d64) = TestData.Measure(index, data, queries, 10, ef: 64);

        Assert.True(r64 >= 0.97, $"recall {r64}");
        Assert.True(r10 < r64, $"ef 10 {r10} vs ef 64 {r64}");
        Assert.True(d10 < d64, $"distances ef 10 {d10} vs ef 64 {d64}");
        Assert.True(d64 < 0.35 * data.Count, $"{d64} distances per query; exact search does {data.Count}");
        // Heuristic: all 2,000 reachable on seeds 1-3. Simple selection left 3 of 2,000 with no path on seeds 2
        // and 3 (their incoming links were cut in trims), so the bound stays at 99%. Measured, not assumed.
        Assert.True(TestData.ReachableOnLayer0(index.Graph) >= 0.99 * data.Count);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void Data_with_many_ties_is_found_too(int seed)
    {
        // Values 0..3 only: many equal distances. Measured recall 0.9995-1.000 at ef 64 (simple: 1.000).
        var data = TestData.Ties(2000, 8, seed);
        var queries = TestData.Ties(200, 8, seed + 100);
        var index = HnswIndex.Build(data, Metric.SquaredL2, m: 8, efConstruction: 100, seed);
        Assert.True(TestData.Measure(index, data, queries, 10, ef: 64).Recall >= 0.99);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void Dot_on_unit_length_vectors_works(int seed)
    {
        var data = TestData.UnitLength(TestData.Uniform(2000, 16, seed));
        var queries = TestData.UnitLength(TestData.Uniform(200, 16, seed + 100));
        var index = HnswIndex.Build(data, Metric.Dot, m: 8, efConstruction: 100, seed);
        Assert.True(TestData.Measure(index, data, queries, 10, ef: 64).Recall >= 0.97);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(5)]
    public void Simple_selection_leaves_clustered_data_split_and_recall_low(int seed)
    {
        // The paper: without the heuristic, HNSW "fails to achieve a high recall for clustered data because
        // the search stucks at the clusters boundaries". With M nearest only, links stay inside a cluster.
        // Measured, seeds 1-5: layer 0 reachable 709 / 1,746 / 1,586 / 1,787 / 96 of 2,000; recall@10 at
        // ef 64 0.909 / 0.842 / 0.906 / 0.721 / 0.891 (uniform data: 0.99). The heuristic (the default) fixes
        // this, see NeighborSelectionTests.The_heuristic_fixes_clustered_data; this test pins the problem.
        var (data, queries) = TestData.Clustered(2000, 200, 16, clusters: 20, spread: 0.5, seed);
        var index = HnswIndex.Build(data, Metric.SquaredL2, m: 8, efConstruction: 100, seed, NeighborSelection.Simple);
        Assert.True(TestData.ReachableOnLayer0(index.Graph) < data.Count);
        Assert.True(TestData.Measure(index, data, queries, 10, ef: 64).Recall < 0.93);
    }

    [Fact]
    public void The_same_seed_builds_the_same_graph()
    {
        var data = TestData.Uniform(500, 8, 1);
        var a = HnswIndex.Build(data, Metric.SquaredL2, 6, 50, seed: 9).Graph;
        var b = HnswIndex.Build(data, Metric.SquaredL2, 6, 50, seed: 9).Graph;
        Assert.Equal(a.EntryPoint, b.EntryPoint);
        for (int id = 0; id < data.Count; id++)
        {
            Assert.Equal(a.Level(id), b.Level(id));
            for (int layer = 0; layer <= a.Level(id); layer++)
                Assert.Equal(a.Neighbors(id, layer).ToArray(), b.Neighbors(id, layer).ToArray());
        }
    }

    [Fact]
    public void Every_node_has_a_link_on_layer_0()
    {
        var data = TestData.Uniform(500, 8, 2);
        var g = HnswIndex.Build(data, Metric.SquaredL2, 4, 40, seed: 2).Graph;
        for (int id = 0; id < g.Count; id++) Assert.False(g.Neighbors(id, 0).IsEmpty);
    }

    [Fact]
    public void The_descent_brings_the_start_point_nearer_than_the_entry_point()
    {
        // Upper layers exist to give layer 0 a good start. Measured, not assumed: on 200 queries the start
        // point after the descent is nearer than the top entry point for 197 of 200 (seed 1, heuristic; 198 with simple).
        var data = TestData.Uniform(2000, 16, 1);
        var queries = TestData.Uniform(200, 16, 101);
        var index = HnswIndex.Build(data, Metric.SquaredL2, m: 8, efConstruction: 100, seed: 1);
        Assert.True(index.Graph.MaxLevel >= 2);
        int nearer = 0;
        for (int i = 0; i < queries.Count; i++)
        {
            var q = queries[i];
            var start = index.DescendToLayer0(q, out int descentDistances);
            float entryScore = Distance.Score(Metric.SquaredL2, q, data[index.Graph.EntryPoint]);
            Assert.True(start.Score <= entryScore);
            if (start.Score < entryScore) nearer++;
            Assert.True(descentDistances > 1);                       // the entry point plus at least one walk step

            // Search's count is the descent's plus layer 0's.
            index.Search(q, 10, 32, out int total);
            var layer0 = new LayerSearch(data.Count);
            layer0.Search(index.Graph, data, Metric.SquaredL2, q, [start], 32, 0);
            Assert.Equal(descentDistances + layer0.LastDistanceCount, total);
        }
        Assert.True(nearer >= 190, $"{nearer} of 200");
    }

    [Fact]
    public void Search_uses_EfSearch()
    {
        var data = TestData.Uniform(1000, 8, 4);
        var index = HnswIndex.Build(data, Metric.SquaredL2, 6, 50, seed: 4);
        var q = TestData.Uniform(1, 8, 5)[0].ToArray();
        index.EfSearch = 12;
        Assert.Equal(index.Search(q, 5, 12, out _), index.Search(q, 5));
    }

    [Fact]
    public void k_above_ef_searches_with_k()
    {
        var index = HnswIndex.Build(SevenPoints, Metric.SquaredL2, 2, 4, seed: 1);
        var all = index.Search([5.5f, 5.5f], 7, ef: 1, out _);
        Assert.Equal(new ExactSearch(SevenPoints, Metric.SquaredL2).Search([5.5f, 5.5f], 7), all);
    }

    [Fact]
    public void Many_threads_can_search_at_once()
    {
        var data = TestData.Uniform(1000, 8, 6);
        var queries = TestData.Uniform(200, 8, 7);
        var index = HnswIndex.Build(data, Metric.SquaredL2, 6, 50, seed: 6);
        var alone = Enumerable.Range(0, queries.Count).Select(i => index.Search(queries[i], 10)).ToArray();
        var together = new Neighbor[queries.Count][];
        Parallel.For(0, queries.Count, new ParallelOptions { MaxDegreeOfParallelism = 8 }, i => together[i] = index.Search(queries[i], 10));
        for (int i = 0; i < queries.Count; i++) Assert.Equal(alone[i], together[i]);
    }

    [Fact]
    public void Empty_and_single_vector_indexes()
    {
        var empty = HnswIndex.Build(new VectorSet([], 2), Metric.SquaredL2, 4, 10, seed: 1);
        Assert.Empty(empty.Search([1f, 1f], 3));
        var one = HnswIndex.Build(new VectorSet([3f, 4f], 2), Metric.SquaredL2, 4, 10, seed: 1);
        Assert.Equal([new Neighbor(0, 25f)], one.Search([0f, 0f], 3, 10, out int distances));
        Assert.Equal(1, distances);
    }

    [Fact]
    public void EfSearch_below_1_is_refused_when_set()
    {
        var index = HnswIndex.Build(SevenPoints, Metric.SquaredL2, 2, 4, 1);
        var e = Assert.Throws<ArgumentOutOfRangeException>(() => index.EfSearch = 0);
        Assert.Equal(nameof(HnswIndex.EfSearch), e.ParamName);
        Assert.Throws<ArgumentOutOfRangeException>(() => index.EfSearch = -5);
        Assert.Equal(64, index.EfSearch);                       // a refused value leaves the old one
        index.EfSearch = 1;
        Assert.Equal(1, index.EfSearch);
    }

    // Finite inputs can still give a NaN score: with Dot, 1e20 * 1e20 + 1e20 * -1e20 is +inf + -inf.
    // Exact search and IVF throw OverflowException on it; HNSW must too, not rank the NaN.

    [Fact]
    public void Overflowing_dot_in_a_search_is_reported_not_ranked()
    {
        var data = new VectorSet([1f, 0f, 0f, 1f, 1e20f, -1e20f, 0.5f, 0.5f], 2);
        var index = HnswIndex.Build(data, Metric.Dot, m: 2, efConstruction: 10, seed: 1);   // builds: no NaN among the data
        Assert.Throws<OverflowException>(() => new ExactSearch(data, Metric.Dot).Search([1e20f, 1e20f], 4));
        Assert.Throws<OverflowException>(() => index.Search([1e20f, 1e20f], 4, 10, out _));
    }

    [Fact]
    public void Overflowing_dot_at_the_entry_point_is_reported()
    {
        // One vector: the search scores only the entry point.
        var index = HnswIndex.Build(new VectorSet([1e20f, -1e20f], 2), Metric.Dot, m: 2, efConstruction: 10, seed: 1);
        Assert.Throws<OverflowException>(() => index.Search([1e20f, 1e20f], 1));
    }

    [Fact]
    public void Overflowing_dot_between_data_vectors_stops_the_build()
    {
        // The second insert scores vector 1 against vector 0: 1e40 - 1e40 in float is +inf + -inf.
        var data = new VectorSet([1e20f, 1e20f, 1e20f, -1e20f], 2);
        Assert.Throws<OverflowException>(() => HnswIndex.Build(data, Metric.Dot, m: 2, efConstruction: 10, seed: 1));
    }

    [Fact]
    public void Overflowing_dot_between_two_candidates_stops_the_selection()
    {
        // Both candidates score fine against the base node; only candidate against candidate is NaN.
        var data = new VectorSet([1f, 0f, 1e20f, 1e20f, 1e20f, -1e20f], 2);
        Neighbor[] sorted = [new Neighbor(1, -1e20f), new Neighbor(2, -1e20f)];
        Assert.Throws<OverflowException>(() => HnswIndex.SelectHeuristic(data, Metric.Dot, sorted, 2));
    }

    [Fact]
    public void Overflowing_dot_when_a_full_list_is_trimmed_is_reported()
    {
        // Node 0's layer-0 list is full (2m = 4 links). Adding a fifth scores every listed node and the new one
        // against node 0 to pick who stays; node 0 against the new node 5 is NaN.
        var data = new VectorSet([1e20f, 1e20f, 1f, 0f, 0f, 1f, 1f, 1f, 2f, 0f, 1e20f, -1e20f], 2);
        var index = new HnswIndex(data, Metric.Dot, m: 2, efConstruction: 10, NeighborSelection.Simple);
        for (int i = 0; i < 6; i++) index.Graph.AddNode(0);
        index.Graph.SetNeighbors(0, 0, [1, 2, 3, 4]);
        Assert.Throws<OverflowException>(() => index.AddLink(0, 5, 0));
    }

    [Fact]
    public void Bad_arguments_throw()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => HnswIndex.Build(SevenPoints, Metric.SquaredL2, 1, 10, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => HnswIndex.Build(SevenPoints, Metric.SquaredL2, 4, 0, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => HnswIndex.Build(SevenPoints, (Metric)99, 4, 10, 1));
        var index = HnswIndex.Build(SevenPoints, Metric.SquaredL2, 2, 4, 1);
        Assert.Throws<ArgumentOutOfRangeException>(() => index.Search([1f, 1f], 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => index.Search([1f, 1f], 1, 0, out _));
        Assert.Throws<ArgumentException>(() => index.Search([1f], 1));
        Assert.Throws<ArgumentException>(() => index.Search([float.PositiveInfinity, 1f], 1));
    }
}
