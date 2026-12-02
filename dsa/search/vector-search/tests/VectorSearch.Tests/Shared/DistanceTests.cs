using System.Numerics;
using VectorSearch;

namespace VectorSearch.Tests;

public class DistanceTests
{
    [Fact]
    public void HandWorkedValues()
    {
        // (1-4)^2 + (2-6)^2 = 9 + 16 = 25
        Assert.Equal(25f, Distance.SquaredL2([1, 2], [4, 6]));
        // 1*3 + 2*4 = 11
        Assert.Equal(11f, Distance.Dot([1, 2], [3, 4]));
        Assert.Equal(25f, Distance.Score(Metric.SquaredL2, [1, 2], [4, 6]));
        Assert.Equal(-11f, Distance.Score(Metric.Dot, [1, 2], [3, 4]));
    }

    [Fact]
    public void DifferentLengthsAreRejected()
    {
        Assert.Throws<ArgumentException>(() => Distance.SquaredL2([1, 2], [1, 2, 3]));
        Assert.Throws<ArgumentException>(() => Distance.Dot([1], [1, 2]));
        Assert.Throws<ArgumentException>(() => Distance.SquaredL2Scalar([1, 2], [1]));
        Assert.Throws<ArgumentException>(() => Distance.DotScalar([1, 2], [1]));
    }

    [Fact]
    public void IntegerInputsGiveExactlyTheScalarResult()
    {
        // Small integers add up exactly in float, in any order, so SIMD and scalar must agree to the bit.
        var rng = new Random(1);
        foreach (int d in Lengths())
            for (int trial = 0; trial < 20; trial++)
            {
                var a = Ints(rng, d);
                var b = Ints(rng, d);
                Assert.Equal(Distance.SquaredL2Scalar(a, b), Distance.SquaredL2(a, b));
                Assert.Equal(Distance.DotScalar(a, b), Distance.Dot(a, b));
            }
    }

    [Fact]
    public void RandomFloatsAgreeWithScalarWithinRoundingBound()
    {
        // SIMD adds in a different order, so results can differ in the last bits. Each way of summing d terms
        // is off from the true sum by at most about d * u * (sum of |terms|), u = 2^-24 (the standard
        // floating-point summation bound). Two such sums differ by at most twice that. We allow 2 * d * 2^-23,
        // which is twice that again, so the test only fails on a real bug, not on rounding.
        var rng = new Random(2);
        foreach (int d in Lengths())
            for (int trial = 0; trial < 50; trial++)
            {
                var a = Floats(rng, d);
                var b = Floats(rng, d);
                double bound = 2.0 * d * Math.Pow(2, -23);

                double l2Terms = 0, dotTerms = 0;
                for (int i = 0; i < d; i++)
                {
                    l2Terms += (double)(a[i] - b[i]) * (a[i] - b[i]);
                    dotTerms += Math.Abs((double)a[i] * b[i]);
                }
                Assert.True(Math.Abs(Distance.SquaredL2(a, b) - Distance.SquaredL2Scalar(a, b)) <= bound * l2Terms + 1e-30);
                Assert.True(Math.Abs(Distance.Dot(a, b) - Distance.DotScalar(a, b)) <= bound * dotTerms + 1e-30);
            }
    }

    /// <summary>Every length from 1 to three vector widths plus one, so the SIMD part and the tail are both hit.</summary>
    static IEnumerable<int> Lengths() => Enumerable.Range(1, 3 * Vector<float>.Count + 1).Append(128);

    internal static float[] Ints(Random rng, int d, int range = 50)
    {
        var v = new float[d];
        for (int i = 0; i < d; i++) v[i] = rng.Next(-range, range + 1);
        return v;
    }

    internal static float[] Floats(Random rng, int d)
    {
        var v = new float[d];
        for (int i = 0; i < d; i++) v[i] = (float)(rng.NextDouble() * 2 - 1);
        return v;
    }
}
