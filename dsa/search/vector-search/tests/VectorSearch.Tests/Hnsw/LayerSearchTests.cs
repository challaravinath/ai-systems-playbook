namespace VectorSearch.Tests.Hnsw;

public class LayerSearchTests
{
    // The seven-point example: A(1,1) B(2,1) C(1,2) G(4,4) D(8,8) E(9,8) F(8,9), ids 0..6.
    // Query (5.5,5.5): G 4.5 (the true nearest), D 12.5, E 18.5, F 18.5, A 40.5, B 32.5, C 32.5.
    static readonly VectorSet SevenPoints = new([1, 1, 2, 1, 1, 2, 4, 4, 8, 8, 9, 8, 8, 9], 2);
    const int A = 0, B = 1, C = 2, G = 3, D = 4, E = 5, F = 6;
    static readonly float[] Query = [5.5f, 5.5f];

    static HnswGraph SevenPointGraph(params (int from, int[] to)[] links)
    {
        var g = new HnswGraph(7, 4);
        for (int i = 0; i < 7; i++) g.AddNode(0);
        foreach (var (from, to) in links) g.SetNeighbors(from, 0, to);
        return g;
    }

    static Neighbor Entry(VectorSet v, int id, float[] q, Metric metric = Metric.SquaredL2) =>
        new(id, Distance.ScoreScalar(metric, q, v[id]));

    [Fact]
    public void From_D_the_walk_reaches_G_which_IVF_with_one_probe_missed()
    {
        // Hand-built links: each cluster linked inside, and G and D linked to each other.
        var g = SevenPointGraph(
            (A, [B, C, G]), (B, [A, C, G]), (C, [A, B, G]), (G, [A, B, C, D]),
            (D, [E, F, G]), (E, [D, F]), (F, [D, E]));
        var search = new LayerSearch(7);

        var result = search.Search(g, SevenPoints, Metric.SquaredL2, Query, [Entry(SevenPoints, D, Query)], ef: 1, layer: 0);

        // Trace: pop D (12.5). E 18.5 and F 18.5 are worse than D with W full: skipped. G 4.5 is better:
        // added, D dropped. Pop G: its neighbours A, B, C (40.5, 32.5, 32.5) are all worse. C is empty.
        Assert.Equal([new Neighbor(G, 4.5f)], result);
        Assert.Equal(6, search.LastDistanceCount);          // E, F, G, then A, B, C; D was visited
    }

    [Fact]
    public void With_ef_1_the_walk_stops_at_D_and_with_ef_2_it_goes_through_E_to_G()
    {
        // D no longer links to G; only E does. E (18.5) is farther than D (12.5).
        var g = SevenPointGraph(
            (A, [B, C, G]), (B, [A, C, G]), (C, [A, B, G]), (G, [A, B, C, E]),
            (D, [E, F]), (E, [D, F, G]), (F, [D, E]));
        var search = new LayerSearch(7);
        var entry = new[] { Entry(SevenPoints, D, Query) };

        // ef = 1: W = {D} is full and E is worse, so E is never explored. A local minimum: same miss as IVF.
        var one = search.Search(g, SevenPoints, Metric.SquaredL2, Query, entry, ef: 1, layer: 0);
        Assert.Equal([new Neighbor(D, 12.5f)], one);
        Assert.Equal(2, search.LastDistanceCount);          // E, F

        // ef = 2: W has room, so E goes in; through E the walk finds G. F ties E at 18.5 and loses on id.
        var two = search.Search(g, SevenPoints, Metric.SquaredL2, Query, entry, ef: 2, layer: 0);
        Assert.Equal([new Neighbor(G, 4.5f), new Neighbor(D, 12.5f)], two);
        Assert.Equal(6, search.LastDistanceCount);          // E, F, G, then A, B, C
    }

    [Fact]
    public void It_stops_when_the_nearest_candidate_is_farther_than_the_farthest_result()
    {
        // Ten points on a line at x = 0..9, each linked to its two neighbours. Query at x = 0.
        var line = new VectorSet(Enumerable.Range(0, 10).Select(i => (float)i).ToArray(), 1);
        var g = new HnswGraph(10, 2);
        for (int i = 0; i < 10; i++) g.AddNode(0);
        for (int i = 0; i < 10; i++)
            g.SetNeighbors(i, 0, i == 0 ? [1] : i == 9 ? [8] : [i - 1, i + 1]);
        float[] q = [0f];
        var search = new LayerSearch(10);

        // Start from 0 (score 0) and 5 (score 25) with ef = 1: W keeps only 0. Pop 0: neighbour 1 (score 1)
        // is worse, skipped. Pop 5: 25 > 0, so stop. 5's neighbours 4 and 6 are never computed.
        var result = search.Search(g, line, Metric.SquaredL2, q, [Entry(line, 0, q), Entry(line, 5, q)], ef: 1, layer: 0);
        Assert.Equal([new Neighbor(0, 0f)], result);
        Assert.Equal(1, search.LastDistanceCount);
    }

    [Fact]
    public void It_returns_at_most_ef_nodes_nearest_first()
    {
        var g = SevenPointGraph(
            (A, [B, C, G]), (B, [A, C, G]), (C, [A, B, G]), (G, [A, B, C, D]),
            (D, [E, F, G]), (E, [D, F]), (F, [D, E]));
        var search = new LayerSearch(7);
        var entry = new[] { Entry(SevenPoints, A, Query) };
        for (int ef = 1; ef <= 9; ef++)
        {
            var result = search.Search(g, SevenPoints, Metric.SquaredL2, Query, entry, ef, layer: 0);
            Assert.Equal(Math.Min(ef, 7), result.Length);
            for (int i = 1; i < result.Length; i++) Assert.True(KBest.Nearer(result[i - 1], result[i]));
        }
    }

    [Theory]
    [InlineData(Metric.SquaredL2, 1)]
    [InlineData(Metric.SquaredL2, 2)]
    [InlineData(Metric.Dot, 3)]
    [InlineData(Metric.Dot, 4)]
    public void On_a_connected_graph_with_ef_equal_to_n_it_matches_exact_search(Metric metric, int seed)
    {
        // With room for every node, W is never full, so every reachable node is added and explored:
        // the result must be the exact ranking. Ring links keep the graph connected; 3 random links each.
        const int n = 300, d = 8;
        var rng = new Random(seed);
        var data = new float[n * d];
        for (int i = 0; i < data.Length; i++) data[i] = (float)(rng.NextDouble() * 2 - 1);
        var v = new VectorSet(data, d);
        var g = new HnswGraph(n, 4);
        for (int i = 0; i < n; i++) g.AddNode(0);
        for (int i = 0; i < n; i++)
        {
            var links = new List<int> { (i + 1) % n };
            while (links.Count < 4)
            {
                int to = rng.Next(n);
                if (to != i && !links.Contains(to)) links.Add(to);
            }
            g.SetNeighbors(i, 0, links.ToArray());
        }
        var q = new float[d];
        for (int i = 0; i < d; i++) q[i] = (float)(rng.NextDouble() * 2 - 1);

        var result = new LayerSearch(n).Search(g, v, metric, q, [new Neighbor(0, Distance.Score(metric, q, v[0]))], ef: n, layer: 0);
        var exact = new ExactSearch(v, metric).Search(q, n);

        Assert.Equal(exact, result);
    }

    [Fact]
    public void It_uses_only_the_links_of_the_layer_it_is_asked_about()
    {
        var g = new HnswGraph(7, 4);
        g.AddNode(1); g.AddNode(0); g.AddNode(0); g.AddNode(1); g.AddNode(1); g.AddNode(0); g.AddNode(0);
        g.SetNeighbors(D, 0, [E, F]);           // layer 0: D only sees E and F
        g.SetNeighbors(D, 1, [G, A]);           // layer 1: D sees G and A
        var search = new LayerSearch(7);
        var entry = new[] { Entry(SevenPoints, D, Query) };

        Assert.Equal([new Neighbor(D, 12.5f)], search.Search(g, SevenPoints, Metric.SquaredL2, Query, entry, 1, layer: 0));
        Assert.Equal([new Neighbor(G, 4.5f)], search.Search(g, SevenPoints, Metric.SquaredL2, Query, entry, 1, layer: 1));
    }

    [Fact]
    public void Back_to_back_searches_do_not_see_each_others_visited_nodes()
    {
        var g = SevenPointGraph(
            (A, [B, C, G]), (B, [A, C, G]), (C, [A, B, G]), (G, [A, B, C, D]),
            (D, [E, F, G]), (E, [D, F]), (F, [D, E]));
        var search = new LayerSearch(7);
        var entry = new[] { Entry(SevenPoints, D, Query) };
        for (int run = 0; run < 3; run++)
        {
            Assert.Equal([new Neighbor(G, 4.5f)], search.Search(g, SevenPoints, Metric.SquaredL2, Query, entry, 1, 0));
            Assert.Equal(6, search.LastDistanceCount);
        }
    }

    [Fact]
    public void The_same_entry_point_given_twice_counts_once()
    {
        var g = SevenPointGraph((D, [E]), (E, [D]));
        var e = Entry(SevenPoints, D, Query);
        var result = new LayerSearch(7).Search(g, SevenPoints, Metric.SquaredL2, Query, [e, e], ef: 5, layer: 0);
        Assert.Equal([new Neighbor(D, 12.5f), new Neighbor(E, 18.5f)], result);
    }

    [Fact]
    public void Bad_arguments_throw()
    {
        var g = SevenPointGraph();
        var search = new LayerSearch(7);
        var entry = new[] { Entry(SevenPoints, D, Query) };
        Assert.Throws<ArgumentOutOfRangeException>(() => search.Search(g, SevenPoints, Metric.SquaredL2, Query, entry, 0, 0));
        Assert.Throws<ArgumentException>(() => search.Search(g, SevenPoints, Metric.SquaredL2, Query, [], 1, 0));
        Assert.Throws<ArgumentException>(() => search.Search(g, SevenPoints, Metric.SquaredL2, Query, entry, 1, 1));       // D not on layer 1
        Assert.Throws<ArgumentException>(() => search.Search(g, SevenPoints, Metric.SquaredL2, [1f], entry, 1, 0));
        Assert.Throws<ArgumentException>(() => search.Search(g, SevenPoints, Metric.SquaredL2, [float.NaN, 1f], entry, 1, 0));
        Assert.Throws<ArgumentException>(() => new LayerSearch(3).Search(g, SevenPoints, Metric.SquaredL2, Query, entry, 1, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new LayerSearch(-1));
    }
}
