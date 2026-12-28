namespace KvCache.Tiers;

/// <summary>
/// One lower tier (CPU memory), a bounded set of block keys. When it's full, adding a key pushes out the key that
/// was added longest ago, and the caller decides what happens to it: moved down to the next tier, or forgotten.
/// The code is a first-in, first-out queue. It is LRU only because of a promise the caller keeps: every key used
/// from this tier is removed from it (moved up to the GPU, as tiers are exclusive). Then no key is used while it
/// stays here, so earliest added is least recently used. A caller that used a key and left it here would get FIFO,
/// not LRU. A lookup whose request is then refused doesn't count as a use, since nothing moves.
/// A queue of keys plus a map from key to its queue node, so a key can leave from the middle in O(1).
/// </summary>
public sealed class LruKeySet
{
    private readonly LinkedList<ulong> _queue = new();
    private readonly Dictionary<ulong, LinkedListNode<ulong>> _nodes = [];

    public LruKeySet(int capacity)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(capacity);
        Capacity = capacity;
    }

    public int Capacity { get; }

    public int Count => _queue.Count;

    public bool Contains(ulong key) => _nodes.ContainsKey(key);

    /// <summary>
    /// Adds a key as the newest. Returns the key pushed out to make room, or null if there was room.
    /// With capacity 0 the key itself comes straight back.
    /// </summary>
    public ulong? Add(ulong key)
    {
        if (_nodes.ContainsKey(key))
            throw new InvalidOperationException($"Key {key} is already in this tier.");
        if (Capacity == 0)
            return key;

        _nodes.Add(key, _queue.AddLast(key));
        if (_queue.Count <= Capacity)
            return null;

        ulong oldest = _queue.First!.Value;
        _queue.RemoveFirst();
        _nodes.Remove(oldest);
        return oldest;
    }

    /// <summary>Takes a key out, wherever it is in the queue. False if it isn't here.</summary>
    public bool Remove(ulong key)
    {
        if (!_nodes.Remove(key, out var node))
            return false;
        _queue.Remove(node);
        return true;
    }
}
