using VectorSearch;
using VectorSearch.Experiments;

namespace VectorSearch.Tests;

/// <summary>The experiment helpers, on small generated files only. Tests never touch the real SIFT data.</summary>
public class ExperimentTests
{
    static string TempFile(byte[] bytes)
    {
        string path = Path.Combine(Path.GetTempPath(), $"vs-{Guid.NewGuid():N}.vecs");
        File.WriteAllBytes(path, bytes);
        return path;
    }

    static byte[] Rows<T>(int d, params T[][] rows) where T : unmanaged
    {
        using var ms = new MemoryStream();
        using var w = new BinaryWriter(ms);
        foreach (var row in rows)
        {
            w.Write(d);
            foreach (var v in row)
                if (v is float f) w.Write(f); else if (v is int i) w.Write(i);
        }
        w.Flush();
        return ms.ToArray();
    }

    [Fact]
    public void ReadsFvecsRowByRow()
    {
        string path = TempFile(Rows(3, [1f, 2f, 3f], [4f, 5f, 6f]));
        try
        {
            var set = Texmex.ReadFvecs(path);
            Assert.Equal(2, set.Count);
            Assert.Equal(3, set.Dimension);
            Assert.Equal([4f, 5f, 6f], set[1].ToArray());
            Assert.Equal(1, Texmex.ReadFvecs(path, maxRows: 1).Count);
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void ReadsIvecs()
    {
        string path = TempFile(Rows(2, [7, 8], [9, 10], [11, 12]));
        try
        {
            var rows = Texmex.ReadIvecs(path);
            Assert.Equal(3, rows.Count);
            Assert.Equal(2, rows.Width);
            Assert.Equal([9, 10], rows[1].ToArray());
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void RejectsBrokenFiles()
    {
        // A row that says a different dimension.
        var bytes = Rows(2, [1f, 2f], [3f, 4f]);
        bytes[12] = 5; // second row's dimension field (offset 4 + 2*4 = 12)
        string mixed = TempFile(bytes);
        // A file cut in the middle of a row.
        string cut = TempFile(Rows(2, [1f, 2f])[..10]);
        try
        {
            Assert.Throws<InvalidDataException>(() => Texmex.ReadFvecs(mixed));
            Assert.Throws<InvalidDataException>(() => Texmex.ReadFvecs(cut));
        }
        finally { File.Delete(mixed); File.Delete(cut); }
    }

    [Fact]
    public void WritesTheSameBytesTheReaderReads()
    {
        string fvecs = Path.Combine(Path.GetTempPath(), $"vs-{Guid.NewGuid():N}.fvecs");
        string ivecs = Path.Combine(Path.GetTempPath(), $"vs-{Guid.NewGuid():N}.ivecs");
        try
        {
            Texmex.WriteFvecs(fvecs, new VectorSet([1f, 2f, 3f, 4f, 5f, 6f], 3));
            Texmex.WriteIvecs(ivecs, new IdRows([7, 8, 9, 10, 11, 12], 2));
            Assert.Equal(Rows(3, [1f, 2f, 3f], [4f, 5f, 6f]), File.ReadAllBytes(fvecs));
            Assert.Equal(Rows(2, [7, 8], [9, 10], [11, 12]), File.ReadAllBytes(ivecs));
            Assert.Equal((2L, 3), Texmex.Shape(fvecs));
            Assert.Equal((3L, 2), Texmex.Shape(ivecs));
        }
        finally { File.Delete(fvecs); File.Delete(ivecs); }
    }

    [Fact]
    public void RecallCountsTrueNeighboursInTheFirstK()
    {
        Neighbor[] found = [new(5, 0), new(9, 1), new(2, 2), new(7, 3)];
        int[] truth = [5, 2, 3, 4];
        Assert.Equal(2 / 3.0, Recall.AtK(found, truth, 3), 12);  // first 3 found {5,9,2} vs true {5,2,3}
        Assert.Equal(1.0, Recall.AtK(found, truth, 1));
        Assert.Equal(0.5, Recall.AtK([new(5, 0)], truth, 2));     // fewer than k found
        // Only the first k of each side count: a true id at position 4 of the truth, or a found id at
        // position 4 of the results, must not add a hit when k = 3.
        Assert.Equal(1 / 3.0, Recall.AtK([new(5, 0), new(4, 1), new(9, 2)], [5, 2, 3, 4], 3), 12);
        Assert.Equal(1 / 3.0, Recall.AtK([new(5, 0), new(9, 1), new(1, 2), new(2, 3)], [5, 2, 3], 3), 12);
        Assert.Throws<ArgumentException>(() => Recall.AtK(found, [1], 2));
        Assert.Throws<ArgumentOutOfRangeException>(() => Recall.AtK(found, truth, 0));
    }

    [Fact]
    public void MeanOverQueriesAveragesRecallAndWorkPerQuery()
    {
        // Three queries, k = 2. Recall 1, 1/2 and 0 (nothing found): mean 1/2. Work 10, 20, 30: mean 20.
        var data = new Dataset(null, new VectorSet([0f], 1), new VectorSet([0f, 0f, 0f], 1), new IdRows([1, 2, 3, 4, 5, 6], 2));
        Neighbor[][] answers = [[new(1, 0), new(2, 1)], [new(3, 0), new(9, 1)], []];
        var (recall, work) = Recall.MeanOverQueries(data, 2, q => (answers[q], 10 * (q + 1)));
        Assert.Equal(0.5, recall, 12);
        Assert.Equal(20.0, work, 12);
    }

    [Fact]
    public void IdsOnlyIvfReturnsExactlyWhatTheRealIndexReturns()
    {
        var rng = new Random(1);
        for (int trial = 0; trial < 10; trial++)
        {
            int d = rng.Next(2, 20), n = rng.Next(50, 800), lists = rng.Next(1, 25);
            var data = new VectorSet(DistanceTests.Floats(rng, n * d), d);
            var km = KMeans.Train(data, lists, seed: trial);
            var a = IvfIndex.Build(data, km, Metric.SquaredL2);
            var b = IdsOnlyIvf.Build(data, km);
            for (int q = 0; q < 10; q++)
            {
                var query = DistanceTests.Floats(rng, d);
                for (int nprobe = 1; nprobe <= lists; nprobe++)
                    Assert.Equal(a.Search(query, 10, nprobe), b.Search(query, 10, nprobe));
            }
        }
    }
}
