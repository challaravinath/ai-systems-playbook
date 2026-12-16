namespace KvCache.Eviction;

/// <summary>
/// Belady's rule (L. A. Belady, IBM Systems Journal, 1966): evict the block whose key is requested again furthest
/// in the future, or never. It needs the future, so it can't run in a real server; it is here as the yardstick
/// the online policies are measured against.
/// <para>
/// It is given the whole access stream up front: every full block of every request, in order, exactly as the
/// cache will report them through OnAccess. Each OnAccess is checked against the stream, so a refused request
/// (which reports nothing) stops the run at the first key that differs. If the next request happens to start
/// with the same keys the check can't see it, so a run should also end with Finished true.
/// </para>
/// <para>
/// For a plain page cache this is the classic optimal rule, and the tests confirm it on small cases by brute
/// force. With prefix lookups it isn't always the best: a key's next request only counts as a hit if every key
/// before it in that request is cached too. With chained keys it matched a brute-force search on every small case
/// tried; with keys that aren't chained it can be beaten (OptimalityTests.With_unchained_keys_ARC_can_beat_Belady).
/// </para>
/// </summary>
public sealed class BeladyPolicy : IEvictionPolicy
{
    private const long Never = long.MaxValue;

    private readonly IReadOnlyList<ulong> _stream;
    private readonly Dictionary<ulong, Queue<long>> _positions = [];
    private readonly Dictionary<int, (ulong Key, long Next)> _kept = [];
    private readonly Dictionary<ulong, int> _keptBlockOf = [];
    private readonly SortedSet<(long Next, int Block)> _byNextUse = [];
    private long _cursor;

    public BeladyPolicy(IReadOnlyList<ulong> stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        _stream = stream;
        for (int i = 0; i < stream.Count; i++)
        {
            if (!_positions.TryGetValue(stream[i], out var queue))
                _positions.Add(stream[i], queue = new Queue<long>());
            queue.Enqueue(i);
        }
    }

    public int Count => _kept.Count;

    /// <summary>True once every access in the stream has been reported, no more and no fewer.</summary>
    public bool Finished => _cursor == _stream.Count;

    public void OnAccess(ulong key, bool hit)
    {
        if (_cursor >= _stream.Count || _stream[(int)_cursor] != key)
        {
            string expected = _cursor < _stream.Count ? _stream[(int)_cursor].ToString() : "the end";
            throw new InvalidOperationException(
                $"Access {_cursor} is key {key}, but the stream has {expected}. Was a request refused?");
        }

        _positions[key].Dequeue();
        _cursor++;

        // A kept block can see its key again without being reused: a cached key behind a request's first miss.
        if (_keptBlockOf.TryGetValue(key, out int block))
        {
            Forget(block);
            Remember(block, key);
        }
    }

    public void OnKept(int block, ulong key)
    {
        if (_kept.ContainsKey(block))
            throw new InvalidOperationException($"Block {block} is already kept.");
        if (_keptBlockOf.ContainsKey(key))
            throw new InvalidOperationException($"Key {key} is already kept.");
        Remember(block, key);
    }

    public void OnReused(int block)
    {
        if (!_kept.ContainsKey(block))
            throw new InvalidOperationException($"Block {block} isn't kept.");
        Forget(block);
    }

    public bool TryEvict(out int block, out ulong key)
    {
        if (_byNextUse.Count == 0)
        {
            (block, key) = (-1, 0);
            return false;
        }

        // Furthest next use; among keys never used again, the highest block id, so runs are repeatable.
        block = _byNextUse.Max.Block;
        key = _kept[block].Key;
        Forget(block);
        return true;
    }

    private long NextUse(ulong key) =>
        _positions.TryGetValue(key, out var queue) && queue.Count > 0 ? queue.Peek() : Never;

    private void Remember(int block, ulong key)
    {
        long next = NextUse(key);
        _kept.Add(block, (key, next));
        _keptBlockOf.Add(key, block);
        _byNextUse.Add((next, block));
    }

    private void Forget(int block)
    {
        var (key, next) = _kept[block];
        _kept.Remove(block);
        _keptBlockOf.Remove(key);
        _byNextUse.Remove((next, block));
    }
}
