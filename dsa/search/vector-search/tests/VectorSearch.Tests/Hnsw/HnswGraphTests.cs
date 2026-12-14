namespace VectorSearch.Tests.Hnsw;

public class HnswGraphTests
{
    [Fact]
    public void A_new_graph_is_empty_with_no_entry_point()
    {
        var g = new HnswGraph(capacity: 4, m: 3);
        Assert.Equal(0, g.Count);
        Assert.Equal(-1, g.EntryPoint);
        Assert.Equal(-1, g.MaxLevel);
        Assert.Equal(3, g.MaxLinks);
        Assert.Equal(6, g.MaxLinks0);
    }

    [Fact]
    public void Ids_follow_the_order_nodes_are_added()
    {
        var g = new HnswGraph(4, 3);
        Assert.Equal(0, g.AddNode(0));
        Assert.Equal(1, g.AddNode(2));
        Assert.Equal(2, g.AddNode(1));
        Assert.Equal(3, g.Count);
        Assert.Equal(2, g.Level(1));
        Assert.Equal(1, g.Level(2));
    }

    [Fact]
    public void Only_a_node_above_the_top_layer_becomes_the_entry_point()
    {
        var g = new HnswGraph(5, 3);
        g.AddNode(0);
        Assert.Equal((0, 0), (g.EntryPoint, g.MaxLevel));
        g.AddNode(0);                       // tie: the old entry point stays
        Assert.Equal((0, 0), (g.EntryPoint, g.MaxLevel));
        g.AddNode(2);
        Assert.Equal((2, 2), (g.EntryPoint, g.MaxLevel));
        g.AddNode(1);                       // lower: no change
        g.AddNode(2);                       // tie at the top: no change
        Assert.Equal((2, 2), (g.EntryPoint, g.MaxLevel));
    }

    [Fact]
    public void A_new_node_has_no_links_on_any_of_its_layers()
    {
        var g = new HnswGraph(2, 3);
        g.AddNode(2);
        for (int layer = 0; layer <= 2; layer++) Assert.True(g.Neighbors(0, layer).IsEmpty);
        Assert.Throws<ArgumentOutOfRangeException>(() => g.Neighbors(0, 3));
    }

    [Fact]
    public void Links_are_stored_per_layer_and_one_way()
    {
        var g = new HnswGraph(4, 3);
        g.AddNode(1); g.AddNode(1); g.AddNode(0); g.AddNode(0);
        g.SetNeighbors(0, 0, [1, 2, 3]);
        g.SetNeighbors(0, 1, [1]);
        Assert.Equal([1, 2, 3], g.Neighbors(0, 0).ToArray());
        Assert.Equal([1], g.Neighbors(0, 1).ToArray());
        Assert.True(g.Neighbors(1, 0).IsEmpty);   // a link from 0 to 1 does not add one from 1 to 0
        Assert.True(g.Neighbors(1, 1).IsEmpty);
    }

    [Fact]
    public void Setting_links_replaces_the_old_list_and_can_shrink_it()
    {
        var g = new HnswGraph(4, 3);
        for (int i = 0; i < 4; i++) g.AddNode(0);
        g.SetNeighbors(0, 0, [1, 2, 3]);
        g.SetNeighbors(0, 0, [3]);
        Assert.Equal([3], g.Neighbors(0, 0).ToArray());
        g.SetNeighbors(0, 0, []);
        Assert.True(g.Neighbors(0, 0).IsEmpty);
        Assert.True(g.Neighbors(1, 0).IsEmpty);   // the next node's block is untouched
    }

    [Fact]
    public void Layer_0_allows_2M_links_and_upper_layers_allow_M()
    {
        var g = new HnswGraph(8, 3);
        g.AddNode(1);
        for (int i = 1; i < 8; i++) g.AddNode(i <= 4 ? 1 : 0);
        g.SetNeighbors(0, 0, [1, 2, 3, 4, 5, 6]);            // 2M = 6
        Assert.Throws<ArgumentException>(() => g.SetNeighbors(0, 0, [1, 2, 3, 4, 5, 6, 7]));
        g.SetNeighbors(0, 1, [1, 2, 3]);                     // M = 3
        Assert.Throws<ArgumentException>(() => g.SetNeighbors(0, 1, [1, 2, 3, 4]));
        Assert.Equal([1, 2, 3, 4, 5, 6], g.Neighbors(0, 0).ToArray());
        Assert.Equal([1, 2, 3], g.Neighbors(0, 1).ToArray());
    }

    [Fact]
    public void Full_lists_on_neighbouring_nodes_do_not_overlap()
    {
        var g = new HnswGraph(3, 2);
        for (int i = 0; i < 3; i++) g.AddNode(1);
        g.SetNeighbors(0, 0, [1, 2]); g.SetNeighbors(1, 0, [0, 2]); g.SetNeighbors(2, 0, [0, 1]);
        g.SetNeighbors(0, 1, [1, 2]); g.SetNeighbors(1, 1, [2, 0]); g.SetNeighbors(2, 1, [1, 0]);
        Assert.Equal([1, 2], g.Neighbors(0, 0).ToArray());
        Assert.Equal([0, 2], g.Neighbors(1, 0).ToArray());
        Assert.Equal([0, 1], g.Neighbors(2, 0).ToArray());
        Assert.Equal([1, 2], g.Neighbors(0, 1).ToArray());
        Assert.Equal([2, 0], g.Neighbors(1, 1).ToArray());
        Assert.Equal([1, 0], g.Neighbors(2, 1).ToArray());
    }

    [Fact]
    public void Full_lists_on_one_node_s_upper_layers_do_not_overlap()
    {
        var g = new HnswGraph(4, 3);
        for (int i = 0; i < 4; i++) g.AddNode(3);
        g.SetNeighbors(0, 1, [1, 2, 3]);
        g.SetNeighbors(0, 2, [2, 3, 1]);
        g.SetNeighbors(0, 3, [3, 1, 2]);
        Assert.Equal([1, 2, 3], g.Neighbors(0, 1).ToArray());
        Assert.Equal([2, 3, 1], g.Neighbors(0, 2).ToArray());
        Assert.Equal([3, 1, 2], g.Neighbors(0, 3).ToArray());
    }

    [Fact]
    public void Bad_links_are_rejected_and_leave_the_old_list()
    {
        var g = new HnswGraph(4, 3);
        g.AddNode(1); g.AddNode(0); g.AddNode(1);
        g.SetNeighbors(0, 0, [1]);
        Assert.Throws<ArgumentException>(() => g.SetNeighbors(0, 0, [0]));       // itself
        Assert.Throws<ArgumentException>(() => g.SetNeighbors(0, 0, [1, 1]));    // twice
        Assert.Throws<ArgumentException>(() => g.SetNeighbors(0, 0, [3]));       // not added yet
        Assert.Throws<ArgumentException>(() => g.SetNeighbors(0, 0, [-1]));
        Assert.Throws<ArgumentException>(() => g.SetNeighbors(0, 1, [1]));       // node 1 is not on layer 1
        Assert.Equal([1], g.Neighbors(0, 0).ToArray());
        g.SetNeighbors(0, 1, [2]);                                               // node 2 is
        Assert.Equal([2], g.Neighbors(0, 1).ToArray());
    }

    [Fact]
    public void Bad_arguments_throw()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new HnswGraph(-1, 3));
        Assert.Throws<ArgumentOutOfRangeException>(() => new HnswGraph(4, 1));
        var g = new HnswGraph(1, 3);
        Assert.Throws<ArgumentOutOfRangeException>(() => g.AddNode(-1));
        Assert.Throws<ArgumentOutOfRangeException>(() => g.Level(0));            // not added yet
        Assert.Throws<ArgumentOutOfRangeException>(() => g.Neighbors(0, 0));
        g.AddNode(0);
        Assert.Throws<InvalidOperationException>(() => g.AddNode(0));            // full
        Assert.Throws<ArgumentOutOfRangeException>(() => g.Neighbors(0, -1));
    }
}
