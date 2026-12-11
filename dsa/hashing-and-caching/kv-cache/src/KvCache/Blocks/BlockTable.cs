namespace KvCache.Blocks;

/// <summary>
/// One sequence's view of its KV: the blocks it uses, in token order, and how many tokens they hold.
/// Token i lives in block Blocks[i / BlockSize] at slot i % BlockSize. Only the last block can be partly filled.
/// </summary>
public sealed class BlockTable
{
    private readonly List<int> _blocks = [];

    public BlockTable(int blockSize)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(blockSize);
        BlockSize = blockSize;
    }

    public int BlockSize { get; }

    public int TokenCount { get; private set; }

    public IReadOnlyList<int> Blocks => _blocks;

    /// <summary>Blocks whose every slot holds a token. Only these can be shared with other sequences.</summary>
    public int FullBlockCount => TokenCount / BlockSize;

    /// <summary>Unused slots in the last block: the only waste paging leaves, always below BlockSize.</summary>
    public int UnusedSlots => _blocks.Count * BlockSize - TokenCount;

    /// <summary>How many more blocks adding this many tokens needs. Free slots in the last block are used first.</summary>
    public int BlocksNeededFor(int tokens)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(tokens);
        long total = (long)TokenCount + tokens;
        long blocks = (total + BlockSize - 1) / BlockSize;
        return checked((int)(blocks - _blocks.Count));
    }

    /// <summary>
    /// Adds tokens, with exactly the new blocks BlocksNeededFor asked for. Internal because the table
    /// trusts its caller to pass blocks taken from the pool; only the allocators in this library do.
    /// </summary>
    internal void Append(int tokens, IReadOnlyList<int> newBlocks)
    {
        ArgumentNullException.ThrowIfNull(newBlocks);
        int needed = BlocksNeededFor(tokens);
        if (newBlocks.Count != needed)
            throw new ArgumentException($"Adding {tokens} token(s) needs {needed} new block(s), got {newBlocks.Count}.", nameof(newBlocks));

        _blocks.AddRange(newBlocks);
        TokenCount = checked(TokenCount + tokens);
    }
}
