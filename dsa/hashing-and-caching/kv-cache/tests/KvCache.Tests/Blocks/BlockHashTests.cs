using KvCache.Blocks;

namespace KvCache.Tests.Blocks;

public class BlockHashTests
{
    private static int[] Tokens(int count, int start = 1) => Enumerable.Range(start, count).ToArray();

    [Fact]
    public void Same_prefix_gives_same_keys()
    {
        var a = BlockHash.ForFullBlocks(Tokens(12), blockSize: 4);
        var b = BlockHash.ForFullBlocks(Tokens(12), blockSize: 4);

        Assert.Equal(3, a.Length);
        Assert.Equal(a, b);
        Assert.Equal(3, a.Distinct().Count());
    }

    [Fact]
    public void A_difference_changes_that_block_and_every_block_after_it()
    {
        var original = Tokens(16);
        var changed = Tokens(16);
        changed[9] = 999;

        var a = BlockHash.ForFullBlocks(original, blockSize: 4);
        var b = BlockHash.ForFullBlocks(changed, blockSize: 4);

        Assert.Equal(a[0], b[0]);
        Assert.Equal(a[1], b[1]);
        Assert.NotEqual(a[2], b[2]);
        Assert.NotEqual(a[3], b[3]);
    }

    /// <summary>
    /// The chain is what makes a key mean "this whole prefix": the same four tokens after a different
    /// first block get a different key.
    /// </summary>
    [Fact]
    public void Same_tokens_after_a_different_prefix_get_a_different_key()
    {
        var a = BlockHash.ForFullBlocks([1, 2, 3, 4, 9, 9, 9, 9], blockSize: 4);
        var b = BlockHash.ForFullBlocks([5, 6, 7, 8, 9, 9, 9, 9], blockSize: 4);

        Assert.NotEqual(a[1], b[1]);
    }

    [Fact]
    public void Partly_filled_last_block_gets_no_key()
    {
        var keys = BlockHash.ForFullBlocks(Tokens(10), blockSize: 4);
        var fullOnly = BlockHash.ForFullBlocks(Tokens(8), blockSize: 4);

        Assert.Equal(fullOnly, keys);
    }

    [Fact]
    public void Too_few_tokens_for_one_block_give_no_keys()
    {
        Assert.Empty(BlockHash.ForFullBlocks([], blockSize: 4));
        Assert.Empty(BlockHash.ForFullBlocks([1, 2, 3], blockSize: 4));
    }

    [Fact]
    public void Order_inside_a_block_matters()
    {
        var a = BlockHash.ForFullBlocks([1, 2, 3, 4], blockSize: 4);
        var b = BlockHash.ForFullBlocks([2, 1, 3, 4], blockSize: 4);

        Assert.NotEqual(a[0], b[0]);
    }

    [Fact]
    public void Different_salts_do_not_share_keys()
    {
        var tenantA = BlockHash.ForFullBlocks(Tokens(12), blockSize: 4, salt: 1);
        var tenantB = BlockHash.ForFullBlocks(Tokens(12), blockSize: 4, salt: 2);

        Assert.Empty(tenantA.Intersect(tenantB));
    }

    /// <summary>
    /// Keys must not change between runs or machines, or results stop being reproducible.
    /// .NET's HashCode is seeded per process, which is why the code doesn't use it. The expected values
    /// were computed independently, with a separate FNV-1a implementation of the same chain, not copied from this
    /// code's output.
    /// </summary>
    [Fact]
    public void Keys_are_fixed_across_runs()
    {
        Assert.Equal(0xA8C7F832281A39C5UL, BlockHash.Root());
        Assert.Equal(0x9A42ECDF0D0E388CUL, BlockHash.ForFullBlocks([1, 2, 3, 4], blockSize: 4)[0]);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-4)]
    public void Block_size_must_be_positive(int blockSize) =>
        Assert.Throws<ArgumentOutOfRangeException>(() => BlockHash.ForFullBlocks(Tokens(8), blockSize));
}
