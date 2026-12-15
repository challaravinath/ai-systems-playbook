using KvCache.Blocks;
using KvCache.Eviction;

namespace KvCache.Tests;

/// <summary>
/// The three-turn example from the README. One session, blocks of 4 tokens.
/// Each turn resends the whole conversation so far:
/// turn 1 is 10 tokens, turn 2 is those 10 plus 6 more, turn 3 is those 16 plus 5 more.
/// Only full blocks get keys, so the partly filled last block of each turn is private.
/// </summary>
public class ThreeTurnExampleTests
{
    private const int BlockSize = 4;

    private static (ulong[] Keys, int Tail) Turn(int tokens)
    {
        var all = Enumerable.Range(1, tokens).ToArray();
        return (BlockHash.ForFullBlocks(all, BlockSize), tokens % BlockSize);
    }

    [Fact]
    public void Each_turn_reuses_every_full_block_of_the_turn_before()
    {
        var cache = new PrefixCache(capacity: 6, BlockSize, new LruPolicy());

        var (k1, tail1) = Turn(10);
        Assert.Equal(new Admission(HitBlocks: 0, MissBlocks: 2, PrivateBlocks: 1), cache.TryAdmit(1, k1, tail1));
        cache.Release(1);

        var (k2, tail2) = Turn(16);
        Assert.Equal(new Admission(HitBlocks: 2, MissBlocks: 2, PrivateBlocks: 0), cache.TryAdmit(2, k2, tail2));
        cache.Release(2);

        var (k3, tail3) = Turn(21);
        Assert.Equal(new Admission(HitBlocks: 4, MissBlocks: 1, PrivateBlocks: 1), cache.TryAdmit(3, k3, tail3));
        cache.Release(3);

        // 11 full blocks looked up over three turns, 6 of them reused: 24 of the 44 prompt tokens in full blocks
        // were not recomputed.
        Assert.Equal(11, cache.Stats.BlocksLookedUp);
        Assert.Equal(6, cache.Stats.HitBlocks);
        Assert.Equal(0, cache.Stats.Evictions);
        Assert.Equal((1, 0, 5), cache.Blocks);
    }

    /// <summary>
    /// The turn-1 tail (tokens 9 and 10) sits in a private block, so turn 2 recomputes it as part of its third
    /// block. Caching only full blocks costs at most one block's worth of tokens per turn.
    /// </summary>
    [Fact]
    public void The_partly_filled_block_is_recomputed_next_turn()
    {
        var (k1, _) = Turn(10);
        var (k2, _) = Turn(16);

        Assert.Equal(k1, k2.Take(2));
        Assert.DoesNotContain(k2[2], k1);
    }

    /// <summary>With 5 blocks turn 3 doesn't fit: its 4 hits are in use, it needs 2 more, and only 1 is empty.</summary>
    [Fact]
    public void With_five_blocks_turn_three_is_refused()
    {
        var cache = new PrefixCache(capacity: 5, BlockSize, new LruPolicy());
        foreach (var (request, tokens) in new[] { (1L, 10), (2L, 16) })
        {
            var (keys, tail) = Turn(tokens);
            cache.TryAdmit(request, keys, tail);
            cache.Release(request);
        }

        var (k3, tail3) = Turn(21);

        Assert.Null(cache.TryAdmit(3, k3, tail3));
        Assert.Equal(1, cache.Stats.Refused);
        Assert.Equal((1, 0, 4), cache.Blocks);
    }
}
