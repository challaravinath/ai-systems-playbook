using System.Diagnostics.CodeAnalysis;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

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
    /// <remarks>
    /// Written for the JIT, not only for the reader: lengths are checked once, the throw is out of line, and the
    /// loop loads with Vector.LoadUnsafe, so there is no range check inside it. Measured 2026-12-10 on SIFT1M, IVF
    /// scanning lists (nlist 256) with .NET's dynamic PGO on, as it is by default: the earlier loop, which sliced
    /// a[i..] and built its error message inline, cost 8.4x exact search per distance once PGO inlined it into the
    /// scan; with the throws out of line 2.5x; with LoadUnsafe 1.05x. Same operations in the same order, so the
    /// results are bit for bit the same.
    /// </remarks>
    public static float SquaredL2(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        CheckLengths(a, b);
        int width = Vector<float>.Count;
        var sum = Vector<float>.Zero;
        int i = 0;
        ref float ra = ref MemoryMarshal.GetReference(a), rb = ref MemoryMarshal.GetReference(b);
        for (; i <= a.Length - width; i += width)
        {
            var diff = Vector.LoadUnsafe(ref ra, (nuint)i) - Vector.LoadUnsafe(ref rb, (nuint)i);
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
        ref float ra = ref MemoryMarshal.GetReference(a), rb = ref MemoryMarshal.GetReference(b);
        for (; i <= a.Length - width; i += width)
            sum += Vector.LoadUnsafe(ref ra, (nuint)i) * Vector.LoadUnsafe(ref rb, (nuint)i);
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
        if (a.Length != b.Length) ThrowDifferentLengths(a.Length, b.Length);
    }

    /// <summary>
    /// The throw lives in its own method, never inlined, so the per-distance check inlines as a compare and a
    /// branch (the same pattern as the .NET libraries' ThrowHelper). Why it matters: see <see cref="SquaredL2"/>.
    /// </summary>
    [DoesNotReturn, MethodImpl(MethodImplOptions.NoInlining)]
    static void ThrowDifferentLengths(int a, int b) =>
        throw new ArgumentException($"Vectors have different lengths ({a} and {b}).");
}
