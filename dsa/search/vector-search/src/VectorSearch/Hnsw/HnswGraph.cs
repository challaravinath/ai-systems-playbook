namespace VectorSearch;

/// <summary>
/// The links of an HNSW index, layer by layer. Malkov and Yashunin (arXiv 1603.09320): "a multi-layer
/// structure consisting from hierarchical set of proximity graphs (layers) for nested subsets of the stored
/// elements". Every node is on layer 0; a node of level l is also on layers 1..l.
///
/// Link limits from the paper: at most Mmax = M links per node on layers above 0, and Mmax0 = 2M on layer 0
/// ("2M is a good choice for Mmax0").
///
/// Storage (ours): layer 0 is one flat int array with a fixed block per node, [count, link, link, ...], so a
/// node's links are one contiguous run and the memory is known up front: n x (1 + 2M) ints. The few nodes
/// that reach layer 1 or higher get one more array each, with a block of (1 + M) ints per upper layer.
///
/// The graph only stores; choosing the links is the insert's job. It is not safe for many threads to change
/// it at once.
/// </summary>
public sealed class HnswGraph
{
    readonly int[] layer0;      // node i's layer-0 block starts at i * (1 + MaxLinks0)
    readonly int[]?[] upper;    // upper[i] = blocks for layers 1..level(i), or null when level(i) = 0
    readonly int[] levels;

    /// <summary>The M of the paper: links per node on layers above 0.</summary>
    public int MaxLinks { get; }

    /// <summary>Mmax0 = 2M: links per node on layer 0.</summary>
    public int MaxLinks0 { get; }

    /// <summary>How many nodes the graph can hold.</summary>
    public int Capacity => levels.Length;

    /// <summary>Nodes added so far; their ids are 0 .. Count - 1, in the order they were added.</summary>
    public int Count { get; private set; }

    /// <summary>Where every search starts: a node on the top layer. -1 while the graph is empty.</summary>
    public int EntryPoint { get; private set; } = -1;

    /// <summary>The top layer. -1 while the graph is empty.</summary>
    public int MaxLevel { get; private set; } = -1;

    public HnswGraph(int capacity, int m)
    {
        if (capacity < 0) throw new ArgumentOutOfRangeException(nameof(capacity), capacity, "Must not be negative.");
        if (m < 2) throw new ArgumentOutOfRangeException(nameof(m), m, "Must be at least 2.");
        MaxLinks = m;
        MaxLinks0 = 2 * m;
        layer0 = new int[checked(capacity * (1 + MaxLinks0))];
        upper = new int[]?[capacity];
        levels = new int[capacity];
    }

    /// <summary>
    /// Adds a node with no links and returns its id. A node above the current top layer becomes the entry
    /// point (paper, Alg. 1: "if l > L ... set enter point for hnsw to q"). On a tie the old entry point stays.
    /// </summary>
    public int AddNode(int level)
    {
        if (level < 0) throw new ArgumentOutOfRangeException(nameof(level), level, "Must not be negative.");
        if (Count == Capacity) throw new InvalidOperationException($"The graph is full ({Capacity} nodes).");
        int id = Count++;
        levels[id] = level;
        if (level > 0) upper[id] = new int[level * (1 + MaxLinks)];
        if (level > MaxLevel)
        {
            MaxLevel = level;
            EntryPoint = id;
        }
        return id;
    }

    /// <summary>The top layer node <paramref name="id"/> is on.</summary>
    public int Level(int id)
    {
        RequireNode(id, nameof(id));
        return levels[id];
    }

    /// <summary>Node <paramref name="id"/>'s links on <paramref name="layer"/>, as a view into the storage.</summary>
    public ReadOnlySpan<int> Neighbors(int id, int layer)
    {
        var block = Block(id, layer);
        return block.Slice(1, block[0]);
    }

    /// <summary>
    /// Replaces node <paramref name="id"/>'s links on <paramref name="layer"/>. Links are one way: a link from
    /// a to b does not add one from b to a. Every link must be another node on that layer, with no repeats, and no
    /// more than the layer allows.
    /// </summary>
    public void SetNeighbors(int id, int layer, ReadOnlySpan<int> links)
    {
        var block = Block(id, layer);
        int limit = block.Length - 1;
        if (links.Length > limit)
            throw new ArgumentException($"{links.Length} links; layer {layer} allows at most {limit}.", nameof(links));
        for (int i = 0; i < links.Length; i++)
        {
            int to = links[i];
            if ((uint)to >= (uint)Count) throw new ArgumentException($"Link to {to}: no such node.", nameof(links));
            if (to == id) throw new ArgumentException($"Node {id} cannot link to itself.", nameof(links));
            if (levels[to] < layer) throw new ArgumentException($"Node {to} is not on layer {layer}.", nameof(links));
            for (int j = 0; j < i; j++)
                if (links[j] == to) throw new ArgumentException($"Link to {to} appears twice.", nameof(links));
        }
        links.CopyTo(block[1..]);
        block[0] = links.Length;
    }

    Span<int> Block(int id, int layer)
    {
        RequireNode(id, nameof(id));
        if (layer < 0 || layer > levels[id])
            throw new ArgumentOutOfRangeException(nameof(layer), layer, $"Node {id} is on layers 0..{levels[id]}.");
        if (layer == 0) return layer0.AsSpan(id * (1 + MaxLinks0), 1 + MaxLinks0);
        return upper[id].AsSpan((layer - 1) * (1 + MaxLinks), 1 + MaxLinks);
    }

    void RequireNode(int id, string name)
    {
        if ((uint)id >= (uint)Count) throw new ArgumentOutOfRangeException(name, id, $"Must be in [0, {Count}).");
    }
}
