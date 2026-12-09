namespace VectorSearch.Tests.Hnsw;

public class LevelGeneratorTests
{
    [Fact]
    public void Ml_is_one_over_ln_M()
    {
        Assert.Equal(1 / Math.Log(16), new LevelGenerator(16, seed: 1).Ml, 12);
        Assert.Equal(1 / Math.Log(2), new LevelGenerator(2, seed: 1).Ml, 12);
    }

    [Fact]
    public void The_same_seed_gives_the_same_levels()
    {
        var a = new LevelGenerator(16, seed: 7);
        var b = new LevelGenerator(16, seed: 7);
        for (int i = 0; i < 1000; i++) Assert.Equal(a.Next(), b.Next());
    }

    [Fact]
    public void Each_layer_holds_about_one_node_in_M_of_the_layer_below()
    {
        // P(level >= j) = M^-j exactly (floor(-ln u / ln M) >= j  <=>  u <= M^-j).
        // n = 200,000 draws, M = 16: expected 12,500 at level >= 1 (sd about 108) and 781 at >= 2 (sd about 28).
        // The bounds are about 5 sd wide, so a correct generator fails them almost never; a wrong mL
        // (for example ln M instead of 1/ln M) is off by thousands.
        const int n = 200_000, m = 16;
        var gen = new LevelGenerator(m, seed: 1);
        int atLeast1 = 0, atLeast2 = 0, atLeast3 = 0;
        for (int i = 0; i < n; i++)
        {
            int level = gen.Next();
            Assert.True(level >= 0);
            if (level >= 1) atLeast1++;
            if (level >= 2) atLeast2++;
            if (level >= 3) atLeast3++;
        }
        Assert.InRange(atLeast1, 12_500 - 540, 12_500 + 540);
        Assert.InRange(atLeast2, 781 - 140, 781 + 140);
        Assert.InRange(atLeast3, 20, 100);          // expected 48.8
    }

    [Fact]
    public void M_below_2_throws()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new LevelGenerator(1, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => new LevelGenerator(0, 1));
    }
}
