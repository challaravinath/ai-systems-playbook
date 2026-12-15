namespace KvCache.Blocks;

/// <summary>
/// Stores each sequence's KV in fixed-size blocks taken from one pool, the way an operating system
/// pages memory. A sequence grows one block at a time, so it never reserves room for tokens it may
/// never produce. The only waste is the unused tail of each sequence's last block.
/// It owns its pool and shares nothing, so a block whose last holder leaves goes straight back to empty.
/// The prefix cache doesn't build on this class: it uses <see cref="BlockPool"/> directly and decides itself
/// whether a block with no holders is kept or emptied.
/// </summary>
public sealed class PagedAllocator
{
    private readonly Dictionary<long, BlockTable> _tables = [];

    public PagedAllocator(int capacity, int blockSize)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(capacity);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(blockSize);
        Pool = new BlockPool(capacity);
        BlockSize = blockSize;
    }

    /// <summary>Internal: a caller changing reference counts here would break the allocator's own counts.</summary>
    internal BlockPool Pool { get; }

    public int BlockSize { get; }

    public int SequenceCount => _tables.Count;

    /// <summary>Tokens stored across all sequences.</summary>
    public long TokensStored { get; private set; }

    /// <summary>Unused slots across all last blocks. Never more than (BlockSize - 1) per sequence.</summary>
    public long UnusedSlots { get; private set; }

    public BlockTable Table(long sequence) =>
        _tables.TryGetValue(sequence, out var table)
            ? table
            : throw new KeyNotFoundException($"Sequence {sequence} has no blocks.");

    /// <summary>
    /// Adds tokens to a sequence, starting it if new. All or nothing: if the pool lacks the blocks,
    /// nothing changes and the call returns false.
    /// </summary>
    public bool TryAppend(long sequence, int tokens)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(tokens);
        bool isNew = !_tables.TryGetValue(sequence, out var table);
        table ??= new BlockTable(BlockSize);

        int needed = table.BlocksNeededFor(tokens);
        if (needed > Pool.EmptyCount)
            return false;

        var taken = new int[needed];
        for (int i = 0; i < needed; i++)
            Pool.TryTake(out taken[i]);

        UnusedSlots -= table.UnusedSlots;
        table.Append(tokens, taken);
        UnusedSlots += table.UnusedSlots;
        TokensStored += tokens;
        if (isNew)
            _tables.Add(sequence, table);
        return true;
    }

    /// <summary>Ends a sequence and empties every block it held.</summary>
    public void Free(long sequence)
    {
        var table = Table(sequence);
        foreach (int block in table.Blocks)
        {
            if (Pool.Release(block) == 0)
                Pool.Return(block);
        }

        TokensStored -= table.TokenCount;
        UnusedSlots -= table.UnusedSlots;
        _tables.Remove(sequence);
    }
}
