using VectorSearch.Experiments;

namespace VectorSearch.Tests;

/// <summary>Loading a dataset by name, on a tiny one written to a temp folder.</summary>
public class DatasetTests : IDisposable
{
    readonly string folder = Path.Combine(Path.GetTempPath(), $"vs-data-{Guid.NewGuid():N}");

    public DatasetTests()
    {
        // Twelve points on a line (0..11), two queries; the answer key on disk is deliberately not the true one,
        // so a test can tell whether it was read from disk or computed.
        Directory.CreateDirectory(folder);
        string F(string part) => Path.Combine(folder, $"tiny_{part}");
        Texmex.WriteFvecs(F("base.fvecs"), new VectorSet([0f, 1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f, 9f, 10f, 11f], 1));
        Texmex.WriteFvecs(F("learn.fvecs"), new VectorSet([0f, 5f], 1));
        Texmex.WriteFvecs(F("query.fvecs"), new VectorSet([0.1f, 10.9f], 1));
        Texmex.WriteIvecs(F("groundtruth.ivecs"), new IdRows([9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8], 10));
        File.WriteAllText(F("about.txt"), "Tiny (test)\nTwelve points on a line.\n");
    }

    public void Dispose() => Directory.Delete(folder, recursive: true);

    ExperimentSettings Settings(params string[] extra) => ExperimentSettings.Parse([folder, "--data", "tiny", .. extra])!;

    [Fact]
    public void The_whole_base_file_uses_the_answer_key_on_disk()
    {
        var data = Dataset.Load(Settings(), withLearn: true);
        Assert.Equal((12, 2, 2), (data.Base.Count, data.Learn!.Count, data.Queries.Count));
        Assert.Equal(9, data.Truth[0][0]);
    }

    [Fact]
    public void A_slice_computes_its_own_answer_key()
    {
        // Only points 0..10 are loaded; query 10.9 is nearest to 10, then 9 (11 is not in the slice).
        var data = Dataset.Load(Settings("--n", "11"), withLearn: false);
        Assert.Null(data.Learn);
        Assert.Equal([10, 9], data.Truth[1][..2].ToArray());
    }

    [Fact]
    public void Reports_describe_the_data_from_its_files()
    {
        Assert.Equal("Tiny (test)", Dataset.Title(Settings()));
        Assert.Equal("Twelve points on a line. Base 12 x 1, learn 2, queries 2; answer key: exact search, computed when the data was generated.",
            Dataset.Describe(Settings()));
        Assert.EndsWith("Used: first 11 base vectors, with the answer key for that slice computed by exact search. Quick run: first 1,000 queries.",
            Dataset.Describe(Settings("--n", "11", "--quick")));
    }
}
