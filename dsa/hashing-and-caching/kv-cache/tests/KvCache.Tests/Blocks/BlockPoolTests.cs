using KvCache.Blocks;

namespace KvCache.Tests.Blocks;

public class BlockPoolTests
{
    [Fact]
    public void NewPoolHasEveryBlockEmpty()
    {
        var pool = new BlockPool(5);

        Assert.Equal(5, pool.EmptyCount);
        Assert.Equal(0, pool.HeldCount);
        Assert.Equal(0, pool.KeptCount);
        Assert.All(Enumerable.Range(0, 5), b => Assert.True(pool.IsEmpty(b)));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    public void CapacityMustBePositive(int capacity) =>
        Assert.Throws<ArgumentOutOfRangeException>(() => new BlockPool(capacity));

    [Fact]
    public void FreshPoolHandsOutLowestIdFirst()
    {
        var pool = new BlockPool(3);

        Assert.True(pool.TryTake(out int a));
        Assert.True(pool.TryTake(out int b));
        Assert.True(pool.TryTake(out int c));

        Assert.Equal([0, 1, 2], new[] { a, b, c });
    }

    [Fact]
    public void TakeFailsOnceEveryBlockIsOut()
    {
        var pool = new BlockPool(2);
        pool.TryTake(out _);
        pool.TryTake(out _);

        Assert.False(pool.TryTake(out _));
        Assert.Equal(0, pool.EmptyCount);
    }

    [Fact]
    public void TakenBlockHasOneHolder()
    {
        var pool = new BlockPool(2);
        pool.TryTake(out int block);

        Assert.Equal(1, pool.RefCount(block));
        Assert.False(pool.IsEmpty(block));
        Assert.Equal(1, pool.HeldCount);
    }

    [Fact]
    public void SharingCountsEveryHolder()
    {
        var pool = new BlockPool(2);
        pool.TryTake(out int block);
        pool.Retain(block);
        pool.Retain(block);

        Assert.Equal(3, pool.RefCount(block));
        Assert.Equal(1, pool.HeldCount);
        Assert.Equal(2, pool.Release(block));
        Assert.Equal(1, pool.Release(block));
        Assert.Equal(1, pool.HeldCount);
    }

    [Fact]
    public void LastReleaseKeepsTheBlockInsteadOfEmptyingIt()
    {
        var pool = new BlockPool(2);
        pool.TryTake(out int block);

        Assert.Equal(0, pool.Release(block));

        Assert.False(pool.IsEmpty(block));
        Assert.Equal(0, pool.HeldCount);
        Assert.Equal(1, pool.KeptCount);
        Assert.Equal(1, pool.EmptyCount);
    }

    [Fact]
    public void KeptBlockCanBeHeldAgain()
    {
        var pool = new BlockPool(1);
        pool.TryTake(out int block);
        pool.Release(block);

        pool.Retain(block);

        Assert.Equal(1, pool.RefCount(block));
        Assert.Equal(1, pool.HeldCount);
        Assert.Equal(0, pool.KeptCount);
    }

    [Fact]
    public void ReturnedBlockIsHandedOutAgain()
    {
        var pool = new BlockPool(1);
        pool.TryTake(out int block);
        pool.Release(block);
        pool.Return(block);

        Assert.True(pool.IsEmpty(block));
        Assert.True(pool.TryTake(out int again));
        Assert.Equal(block, again);
    }

    [Fact]
    public void BlockWithHoldersCannotBeReturned()
    {
        var pool = new BlockPool(1);
        pool.TryTake(out int block);

        Assert.Throws<InvalidOperationException>(() => pool.Return(block));
    }

    [Fact]
    public void EmptyBlockCannotBeReturnedTwice()
    {
        var pool = new BlockPool(1);
        pool.TryTake(out int block);
        pool.Release(block);
        pool.Return(block);

        Assert.Throws<InvalidOperationException>(() => pool.Return(block));
        Assert.Equal(1, pool.EmptyCount);
    }

    [Fact]
    public void EmptyBlockCannotBeShared()
    {
        var pool = new BlockPool(1);

        Assert.Throws<InvalidOperationException>(() => pool.Retain(0));
    }

    [Fact]
    public void ReleaseWithoutHoldersThrows()
    {
        var pool = new BlockPool(1);
        pool.TryTake(out int block);
        pool.Release(block);

        Assert.Throws<InvalidOperationException>(() => pool.Release(block));
        Assert.Equal(0, pool.RefCount(block));
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(3)]
    public void UnknownIdsAreRejected(int block)
    {
        var pool = new BlockPool(3);

        Assert.Throws<ArgumentOutOfRangeException>(() => pool.RefCount(block));
        Assert.Throws<ArgumentOutOfRangeException>(() => pool.Retain(block));
        Assert.Throws<ArgumentOutOfRangeException>(() => pool.Release(block));
        Assert.Throws<ArgumentOutOfRangeException>(() => pool.Return(block));
    }

    /// <summary>
    /// Random take, share, release and return against a plain model of the three states.
    /// After every step: each block is in exactly one state, and empty + held + kept = capacity.
    /// </summary>
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void StatesAlwaysAddUpToCapacity(int seed)
    {
        const int capacity = 8;
        var pool = new BlockPool(capacity);
        var refs = new int[capacity];
        var empty = Enumerable.Repeat(true, capacity).ToArray();
        var rng = new Random(seed);

        for (int step = 0; step < 5_000; step++)
        {
            int block = rng.Next(capacity);
            switch (rng.Next(4))
            {
                case 0:
                    bool took = pool.TryTake(out int got);
                    Assert.Equal(empty.Any(e => e), took);
                    if (took)
                    {
                        Assert.True(empty[got]);
                        empty[got] = false;
                        refs[got] = 1;
                    }
                    break;
                case 1 when !empty[block]:
                    pool.Retain(block);
                    refs[block]++;
                    break;
                case 2 when refs[block] > 0:
                    Assert.Equal(--refs[block], pool.Release(block));
                    break;
                case 3 when !empty[block] && refs[block] == 0:
                    pool.Return(block);
                    empty[block] = true;
                    break;
            }

            for (int b = 0; b < capacity; b++)
            {
                Assert.Equal(refs[b], pool.RefCount(b));
                Assert.Equal(empty[b], pool.IsEmpty(b));
            }
            Assert.Equal(empty.Count(e => e), pool.EmptyCount);
            Assert.Equal(refs.Count(r => r > 0), pool.HeldCount);
            Assert.Equal(Enumerable.Range(0, capacity).Count(b => !empty[b] && refs[b] == 0), pool.KeptCount);
        }
    }
}
