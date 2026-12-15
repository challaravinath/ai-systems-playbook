namespace KvCache.Eviction;

/// <summary>
/// Evicts the kept block that has gone longest without a holder: a queue of kept blocks, oldest at the head,
/// plus a map from block to its queue node so a hit can pull a block out of the middle in O(1).
/// This is the order of vLLM's free queue for cached blocks. vLLM's design doc: "When the head block (least
/// recently used block) of the free queue is cached, we have to evict the block".
/// </summary>
public sealed class LruPolicy : IEvictionPolicy
{
    private readonly LinkedList<(int Block, ulong Key)> _queue = new();
    private readonly Dictionary<int, LinkedListNode<(int Block, ulong Key)>> _nodes = [];

    public int Count => _queue.Count;

    public void OnAccess(ulong key, bool hit)
    {
    }

    public void OnKept(int block, ulong key)
    {
        if (_nodes.ContainsKey(block))
            throw new InvalidOperationException($"Block {block} is already kept.");
        _nodes.Add(block, _queue.AddLast((block, key)));
    }

    public void OnReused(int block)
    {
        if (!_nodes.Remove(block, out var node))
            throw new InvalidOperationException($"Block {block} isn't kept.");
        _queue.Remove(node);
    }

    public bool TryEvict(out int block, out ulong key)
    {
        if (_queue.First is not { } head)
        {
            (block, key) = (-1, 0);
            return false;
        }

        (block, key) = head.Value;
        _queue.RemoveFirst();
        _nodes.Remove(block);
        return true;
    }
}
