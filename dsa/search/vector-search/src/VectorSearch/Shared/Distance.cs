using System.Numerics;

namespace VectorSearch;

/// <summary>
/// Distance functions. The public ones use Vector&lt;T&gt; so the CPU works on several floats per instruction
/// (Vector&lt;float&gt;.Count of them, which depends on the machine). The Scalar versions are plain loops kept as
/// the reference the tests check against.
///
/// SIMD and scalar add the same numbers in a different order, so in float they can differ in the last bits.
/// For integer-valued inputs small enough to be exact in float, both give the same result.
/// </summary>
public static class Distance
{
    /// <summary>The ranking score for <paramref name="metric"/>. Lower is nearer.</summary>
    public static float Score(Metric metric, ReadOnlySpan<float> a, ReadOnlySpan<float> b) => metric switch
    {
        Metric.SquaredL2 => SquaredL2(a, b),
        Metric.Dot => -Dot(a, b),
        _ => throw new ArgumentOutOfRangeException(nameof(metric), metric, null),
    };

    /// <summary>Sum of (a[i] - b[i])^2.</summary>
    public static float SquaredL2(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        CheckLengths(a, b);
        int width = Vector<float>.Count;
        var sum = Vector<float>.Zero;
        int i = 0;
        for (; i <= a.Length - width; i += width)
        {
            var diff = new Vector<float>(a[i..]) - new Vector<float>(b[i..]);
            sum += diff * diff;
        }
        float total = Vector.Sum(sum);
        for (; i < a.Length; i++) // the tail when the length is not a multiple of the vector width
        {
            float diff = a[i] - b[i];
            total += diff * diff;
        }
        return total;
    }

    /// <summary>Sum of a[i] * b[i].</summary>
    public static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        CheckLengths(a, b);
        int width = Vector<float>.Count;
        var sum = Vector<float>.Zero;
        int i = 0;
        for (; i <= a.Length - width; i += width)
            sum += new Vector<float>(a[i..]) * new Vector<float>(b[i..]);
        float total = Vector.Sum(sum);
        for (; i < a.Length; i++)
            total += a[i] * b[i];
        return total;
    }

    /// <summary>Reference version of <see cref="Score"/>, one element at a time.</summary>
    internal static float ScoreScalar(Metric metric, ReadOnlySpan<float> a, ReadOnlySpan<float> b) => metric switch
    {
        Metric.SquaredL2 => SquaredL2Scalar(a, b),
        Metric.Dot => -DotScalar(a, b),
        _ => throw new ArgumentOutOfRangeException(nameof(metric), metric, null),
    };

    internal static float SquaredL2Scalar(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        CheckLengths(a, b);
        float total = 0;
        for (int i = 0; i < a.Length; i++)
        {
            float diff = a[i] - b[i];
            total += diff * diff;
        }
        return total;
    }

    internal static float DotScalar(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        CheckLengths(a, b);
        float total = 0;
        for (int i = 0; i < a.Length; i++)
            total += a[i] * b[i];
        return total;
    }

    static void CheckLengths(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        if (a.Length != b.Length)
            throw new ArgumentException($"Vectors have different lengths ({a.Length} and {b.Length}).");
    }
}
