namespace KvCache.Blocks;

/// <summary>
/// The fixed set of KV blocks on one device. Every block is in exactly one of three states:
/// empty (on the empty list, ready to hand out), held (one or more sequences use it, ref count at least 1),
/// or kept (no holders, but its KV is still there for a later prefix hit). The pool only tracks
/// empty and held; deciding which kept block to give up belongs to the cache built on top of it.
/// </summary>
public sealed class BlockPool
{
    private readonly int[] _refCounts;
    private readonly bool[] _isEmpty;
    private readonly Stack<int> _empty;

    public BlockPool(int capacity)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(capacity);
        _refCounts = new int[capacity];
        _isEmpty = new bool[capacity];
        _empty = new Stack<int>(capacity);
        for (int block = capacity - 1; block >= 0; block--)
        {
            _empty.Push(block);
            _isEmpty[block] = true;
        }
    }

    public int Capacity => _refCounts.Length;

    /// <summary>Blocks on the empty list.</summary>
    public int EmptyCount => _empty.Count;

    /// <summary>Blocks with at least one holder.</summary>
    public int HeldCount { get; private set; }

    /// <summary>Blocks with no holders that still carry KV: Capacity = EmptyCount + HeldCount + KeptCount.</summary>
    public int KeptCount => Capacity - EmptyCount - HeldCount;

    /// <summary>
    /// Takes an empty block and gives it one holder. Returns false if no block is empty.
    /// Blocks come out lowest id first while the pool is fresh, so runs are repeatable.
    /// </summary>
    public bool TryTake(out int block)
    {
        if (!_empty.TryPop(out block))
            return false;

        _isEmpty[block] = false;
        _refCounts[block] = 1;
        HeldCount++;
        return true;
    }

    public int RefCount(int block)
    {
        CheckId(block);
        return _refCounts[block];
    }

    public bool IsEmpty(int block)
    {
        CheckId(block);
        return _isEmpty[block];
    }

    /// <summary>Adds a holder: a second sequence sharing the block, or a kept block coming back into use.</summary>
    public void Retain(int block)
    {
        CheckId(block);
        if (_isEmpty[block])
            throw new InvalidOperationException($"Block {block} is empty, so there is nothing to share.");

        if (_refCounts[block] == 0)
            HeldCount++;
        _refCounts[block]++;
    }

    /// <summary>Removes a holder and returns how many are left. At zero the block is kept, not emptied.</summary>
    public int Release(int block)
    {
        CheckId(block);
        if (_refCounts[block] == 0)
            throw new InvalidOperationException($"Block {block} has no holders to release.");

        _refCounts[block]--;
        if (_refCounts[block] == 0)
            HeldCount--;
        return _refCounts[block];
    }

    /// <summary>Puts a block with no holders back on the empty list. Its KV is gone after this.</summary>
    public void Return(int block)
    {
        CheckId(block);
        if (_isEmpty[block])
            throw new InvalidOperationException($"Block {block} is already empty.");
        if (_refCounts[block] != 0)
            throw new InvalidOperationException($"Block {block} still has {_refCounts[block]} holder(s).");

        _isEmpty[block] = true;
        _empty.Push(block);
    }

    private void CheckId(int block)
    {
        if ((uint)block >= (uint)Capacity)
            throw new ArgumentOutOfRangeException(nameof(block), block, $"Block ids run from 0 to {Capacity - 1}.");
    }
}
