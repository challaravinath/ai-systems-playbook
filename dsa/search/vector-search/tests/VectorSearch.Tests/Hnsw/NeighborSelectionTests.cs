namespace VectorSearch.Tests.Hnsw;

public class NeighborSelectionTests
{
    // Base node at the origin (id 0). Candidates, nearest first:
    //   a (1, 0)    score 1      b (2, 0)    score 4      c (0, 1.5)  score 2.25
    // Sorted by score: a 1, c 2.25, b 4.
    static readonly VectorSet Points = new([0, 0, 1, 0, 2, 0, 0, 1.5f], 2);
    const int A = 1, B = 2, C = 3;
    static readonly Neighbor[] Sorted = [new(A, 1f), new(C, 2.25f), new(B, 4f)];

    [Fact]
    public void Simple_takes_the_nearest()
    {
        Assert.Equal([A, C], HnswIndex.SelectNearest(Sorted, 2));
        Assert.Equal([A, C, B], HnswIndex.SelectNearest(Sorted, 3));
    }

    [Fact]
    public void The_heuristic_drops_a_candidate_that_sits_behind_a_kept_one()
    {
        // a is kept. c: to base 2.25, to a 1 + 2.25 = 3.25, nearer to the base: kept.
        // b: to base 4, to a 1: b is behind a (nearer to a than to the base): dropped, even with room for 3.
        Assert.Equal([A, C], HnswIndex.SelectHeuristic(Points, Metric.SquaredL2, Sorted, 3));
    }

    [Fact]
    public void The_heuristic_stops_at_the_limit()
    {
        Assert.Equal([A], HnswIndex.SelectHeuristic(Points, Metric.SquaredL2, Sorted, 1));
    }

    [Fact]
    public void An_equal_distance_counts_as_behind()
    {
        // Base (0,0), a (1,0) score 1, h (0.5,1) score 1.25. h is 1.25 from the base and 1.25 from a:
        // not strictly nearer to the base, so it is dropped (ours: ties go against the candidate).
        var v = new VectorSet([0, 0, 1, 0, 0.5f, 1], 2);
        Neighbor[] sorted = [new(1, 1f), new(2, 1.25f)];
        Assert.Equal([1], HnswIndex.SelectHeuristic(v, Metric.SquaredL2, sorted, 2));
    }

    [Fact]
    public void At_a_cluster_edge_simple_links_stay_home_and_the_heuristic_reaches_across()
    {
        // The idea of the paper's Fig. 2. Base (0,0) at the edge of its cluster: p1 (-0.1,0) score 0.01,
        // p2 (-0.2,0) score 0.04. The other cluster: f1 (1,0) score 1, f2 (1.1,0) score 1.21. M = 2.
        // Simple: p1, p2, both at home.
        // Heuristic: p1 kept. p2 is 0.01 from p1 but 0.04 from the base: behind p1, dropped.
        // f1 is 1 from the base and 1.21 from p1: kept. One link reaches the other cluster.
        var v = new VectorSet([0, 0, -0.1f, 0, -0.2f, 0, 1, 0, 1.1f, 0], 2);
        Neighbor[] sorted = [new(1, 0.01f), new(2, 0.04f), new(3, 1f), new(4, 1.21f)];
        Assert.Equal([1, 2], HnswIndex.SelectNearest(sorted, 2));
        Assert.Equal([1, 3], HnswIndex.SelectHeuristic(v, Metric.SquaredL2, sorted, 2));
    }

    [Theory]
    [InlineData(NeighborSelection.Simple, new[] { 1, 2, 3, 4 })]
    [InlineData(NeighborSelection.Heuristic, new[] { 1, 5 })]
    public void A_full_node_is_trimmed_with_the_same_selection(NeighborSelection selection, int[] expected)
    {
        // M = 2, so layer 0 holds 4 links. Node 0 at (0,0) links to four home points p1..p4 at x = -0.1 .. -0.4.
        // A new link arrives from f (1,0). The paper: the list "gets shrunk by the same algorithm that used for
        // the neighbors selection".
        // Simple keeps the 4 nearest (p1..p4, all at home; f at 1 is the farthest and goes).
        // Heuristic keeps p1; p2, p3, p4 are each behind p1; f is 1 from node 0 and 1.21 from p1: kept.
        // With no keepPrunedConnections, node 0 ends with 2 links, not 4.
        var v = new VectorSet([0, 0, -0.1f, 0, -0.2f, 0, -0.3f, 0, -0.4f, 0, 1, 0], 2);
        var index = new HnswIndex(v, Metric.SquaredL2, 2, 10, selection);
        for (int i = 0; i < 6; i++) index.Graph.AddNode(0);
        index.Graph.SetNeighbors(0, 0, [1, 2, 3, 4]);
        index.AddLink(0, 5, 0);
        Assert.Equal(expected, index.Graph.Neighbors(0, 0).ToArray());
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(5)]
    public void The_heuristic_fixes_clustered_data(int seed)
    {
        // Same data and settings as Simple_selection_leaves_clustered_data_split_and_recall_low.
        // Measured 2026-12-09, seeds 1-5: recall@10 at ef 64 1.000 on all five (simple: 0.72-0.91);
        // layer 0 reachable 2000 / 1999 / 2000 / 2000 / 2000 (simple: 709 / 1746 / 1586 / 1787 / 96).
        var (data, queries) = TestData.Clustered(2000, 200, 16, clusters: 20, spread: 0.5, seed);
        var index = HnswIndex.Build(data, Metric.SquaredL2, m: 8, efConstruction: 100, seed, NeighborSelection.Heuristic);
        Assert.True(TestData.ReachableOnLayer0(index.Graph) >= 0.99 * data.Count);
        Assert.True(TestData.Measure(index, data, queries, 10, ef: 64).Recall >= 0.99);
    }

    [Fact]
    public void Heuristic_is_the_default()
    {
        var index = HnswIndex.Build(TestData.Uniform(10, 2, 1), Metric.SquaredL2, 2, 4, 1);
        Assert.Equal(NeighborSelection.Heuristic, index.Selection);
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            HnswIndex.Build(TestData.Uniform(10, 2, 1), Metric.SquaredL2, 2, 4, 1, (NeighborSelection)9));
    }
}
