namespace VectorSearch;

/// <summary>
/// n vectors of the same dimension d, stored row after row in one float array: vector i sits at
/// positions i*d to i*d + d - 1. One block of memory instead of one array per vector.
///
/// The set keeps the array it is given and does not copy it (SIFT1M is 1,000,000 x 128 floats = 512 MB,
/// so a copy would double that). Do not change the array afterwards.
/// </summary>
public sealed class VectorSet
{
    readonly float[] data;

    /// <summary>Number of vectors.</summary>
    public int Count { get; }

    /// <summary>Length of every vector.</summary>
    public int Dimension { get; }

    public VectorSet(float[] data, int dimension)
    {
        ArgumentNullException.ThrowIfNull(data);
        if (dimension < 1) throw new ArgumentOutOfRangeException(nameof(dimension), dimension, "Must be at least 1.");
        if (data.Length % dimension != 0)
            throw new ArgumentException($"Length {data.Length} is not a whole number of vectors of dimension {dimension}.", nameof(data));
        RequireFinite(data, nameof(data));
        this.data = data;
        Dimension = dimension;
        Count = data.Length / dimension;
    }

    /// <summary>Vector <paramref name="id"/>, as a view into the shared array.</summary>
    public ReadOnlySpan<float> this[int id]
    {
        get
        {
            if ((uint)id >= (uint)Count) throw new ArgumentOutOfRangeException(nameof(id), id, $"Must be in [0, {Count}).");
            return data.AsSpan(id * Dimension, Dimension);
        }
    }

    /// <summary>NaN or infinity would break the ordering of scores, so they are rejected at the door.</summary>
    internal static void RequireFinite(ReadOnlySpan<float> values, string name)
    {
        for (int i = 0; i < values.Length; i++)
            if (!float.IsFinite(values[i]))
                throw new ArgumentException($"Value at position {i} is {values[i]}; only finite numbers are allowed.", name);
    }
}
