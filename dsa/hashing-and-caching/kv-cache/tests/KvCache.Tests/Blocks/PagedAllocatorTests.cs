using KvCache.Blocks;

namespace KvCache.Tests.Blocks;

public class PagedAllocatorTests
{
    /// <summary>Turn 1 of the three-turn example: 10 tokens in blocks of 4 use 3 blocks and leave 2 slots unused.</summary>
    [Fact]
    public void Ten_tokens_in_blocks_of_four_use_three_blocks()
    {
        var kv = new PagedAllocator(capacity: 8, blockSize: 4);

        Assert.True(kv.TryAppend(sequence: 1, tokens: 10));

        var table = kv.Table(1);
        Assert.Equal([0, 1, 2], table.Blocks);
        Assert.Equal(10, table.TokenCount);
        Assert.Equal(2, table.FullBlockCount);
        Assert.Equal(2, table.UnusedSlots);
        Assert.Equal(2, kv.UnusedSlots);
        Assert.Equal(5, kv.Pool.EmptyCount);
    }

    [Fact]
    public void Growing_fills_the_last_block_before_taking_a_new_one()
    {
        var kv = new PagedAllocator(capacity: 8, blockSize: 4);
        kv.TryAppend(1, 10);

        kv.TryAppend(1, 2);
        Assert.Equal(3, kv.Table(1).Blocks.Count);
        Assert.Equal(0, kv.UnusedSlots);

        kv.TryAppend(1, 1);
        Assert.Equal(4, kv.Table(1).Blocks.Count);
        Assert.Equal(3, kv.UnusedSlots);
    }

    [Fact]
    public void Append_is_all_or_nothing()
    {
        var kv = new PagedAllocator(capacity: 3, blockSize: 4);
        kv.TryAppend(1, 8);

        Assert.False(kv.TryAppend(2, 5));

        Assert.Equal(1, kv.SequenceCount);
        Assert.Equal(1, kv.Pool.EmptyCount);
        Assert.Equal(8, kv.TokensStored);
        Assert.Throws<KeyNotFoundException>(() => kv.Table(2));
    }

    [Fact]
    public void Failed_append_leaves_an_existing_sequence_unchanged()
    {
        var kv = new PagedAllocator(capacity: 3, blockSize: 4);
        kv.TryAppend(1, 10);

        Assert.False(kv.TryAppend(1, 7));

        Assert.Equal(10, kv.Table(1).TokenCount);
        Assert.Equal(3, kv.Table(1).Blocks.Count);
        Assert.Equal(2, kv.UnusedSlots);
        Assert.Equal(10, kv.TokensStored);
        Assert.Equal(0, kv.Pool.EmptyCount);
    }

    [Fact]
    public void Free_empties_every_block_of_the_sequence()
    {
        var kv = new PagedAllocator(capacity: 8, blockSize: 4);
        kv.TryAppend(1, 10);
        kv.TryAppend(2, 4);

        kv.Free(1);

        Assert.Equal(1, kv.SequenceCount);
        Assert.Equal(7, kv.Pool.EmptyCount);
        Assert.Equal(4, kv.TokensStored);
        Assert.Equal(0, kv.UnusedSlots);
        Assert.Throws<KeyNotFoundException>(() => kv.Free(1));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-3)]
    public void Append_needs_at_least_one_token(int tokens)
    {
        var kv = new PagedAllocator(capacity: 2, blockSize: 4);

        Assert.Throws<ArgumentOutOfRangeException>(() => kv.TryAppend(1, tokens));
    }

    [Fact]
    public void Table_rejects_the_wrong_number_of_blocks()
    {
        var table = new BlockTable(blockSize: 4);

        Assert.Throws<ArgumentException>(() => table.Append(5, [0]));
        Assert.Equal(0, table.TokenCount);
    }

    /// <summary>
    /// The point of paging: random growth and frees never waste more than one partial block per sequence,
    /// the counters match the tables, and every block is either held by exactly one sequence or empty.
    /// </summary>
    [Theory]
    [InlineData(1, 1)]
    [InlineData(2, 4)]
    [InlineData(3, 16)]
    public void Waste_never_exceeds_one_partial_block_per_sequence(int seed, int blockSize)
    {
        const int capacity = 24;
        var kv = new PagedAllocator(capacity, blockSize);
        var live = new HashSet<long>();
        var rng = new Random(seed);
        int appended = 0, refused = 0;

        for (int step = 0; step < 3_000; step++)
        {
            long sequence = rng.Next(10);
            if (live.Contains(sequence) && rng.Next(3) == 0)
            {
                kv.Free(sequence);
                live.Remove(sequence);
            }
            else if (kv.TryAppend(sequence, rng.Next(1, 3 * blockSize)))
            {
                live.Add(sequence);
                appended++;
            }
            else
            {
                refused++;
            }

            var tables = live.Select(kv.Table).ToList();
            Assert.True(kv.UnusedSlots <= (long)(blockSize - 1) * live.Count);
            Assert.Equal(tables.Sum(t => (long)t.UnusedSlots), kv.UnusedSlots);
            Assert.Equal(tables.Sum(t => (long)t.TokenCount), kv.TokensStored);

            var held = tables.SelectMany(t => t.Blocks).ToList();
            Assert.Equal(held.Count, held.Distinct().Count());
            Assert.All(held, b => Assert.Equal(1, kv.Pool.RefCount(b)));
            Assert.Equal(capacity, held.Count + kv.Pool.EmptyCount);
        }

        // The run must exercise both paths, or the checks above prove little.
        Assert.True(appended > 500, $"only {appended} appends succeeded");
        Assert.True(refused > 300, $"only {refused} appends were refused");
    }
}
