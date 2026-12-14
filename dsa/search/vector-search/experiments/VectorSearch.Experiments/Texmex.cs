using System.Buffers.Binary;
using System.Runtime.InteropServices;

namespace VectorSearch.Experiments;

/// <summary>Rows of integer ids, for example the ground-truth nearest neighbours of each query.</summary>
public sealed class IdRows(int[] data, int width)
{
    public int Width { get; } = width;
    public int Count { get; } = width == 0 ? 0 : data.Length / width;
    public ReadOnlySpan<int> this[int row] => data.AsSpan(row * Width, Width);
}

/// <summary>
/// Reads the TEXMEX .fvecs and .ivecs files (SIFT1M and friends, http://corpus-texmex.irisa.fr/).
/// Format, from that page: "The vectors are stored in raw little endian. Each vector takes 4+d*4 bytes for
/// .fvecs and .ivecs formats": a 4-byte int d, then d values (float for .fvecs, int for .ivecs).
/// Every row must repeat the same d, or the file is rejected. The writers produce the same format, so data we
/// generate ourselves loads through the same reader as SIFT1M.
/// </summary>
public static class Texmex
{
    public static VectorSet ReadFvecs(string path, int maxRows = int.MaxValue)
    {
        var (values, d) = Read<float>(path, maxRows);
        return new VectorSet(values, d);
    }

    public static IdRows ReadIvecs(string path, int maxRows = int.MaxValue)
    {
        var (values, d) = Read<int>(path, maxRows);
        return new IdRows(values, d);
    }

    public static void WriteFvecs(string path, VectorSet vectors)
    {
        ArgumentNullException.ThrowIfNull(vectors);
        Write(path, vectors.Count, vectors.Dimension, (i, row) => MemoryMarshal.AsBytes(vectors[i]).CopyTo(row));
    }

    public static void WriteIvecs(string path, IdRows rows)
    {
        ArgumentNullException.ThrowIfNull(rows);
        Write(path, rows.Count, rows.Width, (i, row) => MemoryMarshal.AsBytes(rows[i]).CopyTo(row));
    }

    /// <summary>Rows and dimension from the file's length and first row, without reading the values.</summary>
    public static (long Rows, int Dimension) Shape(string path)
    {
        using var file = File.OpenRead(path);
        if (file.Length == 0) return (0, 1);
        Span<byte> head = stackalloc byte[4];
        file.ReadExactly(head);
        int d = BinaryPrimitives.ReadInt32LittleEndian(head);
        if (d < 1) throw new InvalidDataException($"{path}: first row says dimension {d}.");
        return (file.Length / (4 + 4L * d), d);
    }

    delegate void RowWriter(int row, Span<byte> values);

    static void Write(string path, int rows, int d, RowWriter fill)
    {
        if (!BitConverter.IsLittleEndian) throw new PlatformNotSupportedException("The files are little endian; this writer copies bytes as they are.");
        using var file = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20);
        var buffer = new byte[4 + 4 * d];
        BinaryPrimitives.WriteInt32LittleEndian(buffer, d);
        for (int i = 0; i < rows; i++)
        {
            fill(i, buffer.AsSpan(4));
            file.Write(buffer);
        }
    }

    static (T[] Values, int Dimension) Read<T>(string path, int maxRows) where T : unmanaged
    {
        if (!BitConverter.IsLittleEndian) throw new PlatformNotSupportedException("The files are little endian; this reader copies bytes as they are.");
        using var file = File.OpenRead(path);
        if (file.Length == 0) return ([], 1);

        Span<byte> head = stackalloc byte[4];
        file.ReadExactly(head);
        int d = BinaryPrimitives.ReadInt32LittleEndian(head);
        if (d < 1) throw new InvalidDataException($"{path}: first row says dimension {d}.");

        long rowBytes = 4 + 4L * d;
        if (file.Length % rowBytes != 0)
            throw new InvalidDataException($"{path}: length {file.Length} is not a whole number of {rowBytes}-byte rows.");
        long rows = Math.Min(file.Length / rowBytes, maxRows);
        if (rows * d > Array.MaxLength) throw new InvalidDataException($"{path}: {rows} x {d} values do not fit in one array.");

        var values = new T[rows * d];
        var buffer = new byte[rowBytes];
        file.Position = 0;
        for (long i = 0; i < rows; i++)
        {
            file.ReadExactly(buffer);
            int rowD = BinaryPrimitives.ReadInt32LittleEndian(buffer);
            if (rowD != d) throw new InvalidDataException($"{path}: row {i} says dimension {rowD}, expected {d}.");
            MemoryMarshal.Cast<byte, T>(buffer.AsSpan(4)).CopyTo(values.AsSpan(ValueIndex(i, d), d));
        }
        return (values, d);
    }

    /// <summary>
    /// Where row <paramref name="row"/> starts in the values array. Counted in values, not bytes, in long: the
    /// byte offset of a row passes int.MaxValue at 4,194,304 rows of 128, well inside one array.
    /// </summary>
    internal static int ValueIndex(long row, int d) => checked((int)(row * d));
}
