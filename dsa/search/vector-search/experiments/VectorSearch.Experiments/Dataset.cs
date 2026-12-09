namespace VectorSearch.Experiments;

/// <summary>
/// One dataset in the TEXMEX layout: {name}_base.fvecs, {name}_learn.fvecs, {name}_query.fvecs and
/// {name}_groundtruth.ivecs in the data folder. "sift" is SIFT1M as downloaded; any other name is data we
/// generated, with a {name}_about.txt whose first line is its title and second line says what it is.
/// </summary>
public sealed record Dataset(VectorSet? Learn, VectorSet Base, VectorSet Queries, IdRows Truth)
{
    public const string Sift = "sift";

    /// <summary>
    /// Base vectors up to the settings' limit; queries all (quick: first 1,000). The answer key on disk is for
    /// the whole base file; on a slice it is computed by exact search instead.
    /// </summary>
    public static Dataset Load(ExperimentSettings s, bool withLearn)
    {
        var learn = withLearn ? Texmex.ReadFvecs(FilePath(s, "learn.fvecs")) : null;
        var baseSet = Texmex.ReadFvecs(FilePath(s, "base.fvecs"), s.BaseLimit);
        var queries = Texmex.ReadFvecs(FilePath(s, "query.fvecs"), s.Quick ? 1000 : int.MaxValue);
        var truth = IsWhole(s)
            ? Texmex.ReadIvecs(FilePath(s, "groundtruth.ivecs"), queries.Count)
            : AnswerKey.Compute(baseSet, queries, ExperimentSettings.K);
        return new Dataset(learn, baseSet, queries, truth);
    }

    /// <summary>For report headings: "SIFT1M", or the generated data's title.</summary>
    public static string Title(ExperimentSettings s) => s.DataName == Sift ? "SIFT1M" : AboutLines(s)[0];

    /// <summary>
    /// For a report: what the data is, its sizes on disk, where the answer key comes from, and what part of it
    /// this run used.
    /// </summary>
    public static string Describe(ExperimentSettings s)
    {
        var (n, d) = Texmex.Shape(FilePath(s, "base.fvecs"));
        long learn = Texmex.Shape(FilePath(s, "learn.fvecs")).Rows, queries = Texmex.Shape(FilePath(s, "query.fvecs")).Rows;
        string what = s.DataName == Sift ? "SIFT1M (TEXMEX, CC0)." : AboutLines(s)[1];
        string key = s.DataName == Sift ? "the shipped ground truth" : "exact search, computed when the data was generated";
        string used = (IsWhole(s) ? "" : $" Used: first {s.BaseLimit:N0} base vectors, with the answer key for that slice computed by exact search.")
            + (s.Quick ? " Quick run: first 1,000 queries." : "");
        return $"{what} Base {n:N0} x {d}, learn {learn:N0}, queries {queries:N0}; answer key: {key}.{used}";
    }

    static bool IsWhole(ExperimentSettings s) => s.BaseLimit >= Texmex.Shape(FilePath(s, "base.fvecs")).Rows;

    static string FilePath(ExperimentSettings s, string part) => Path.Combine(s.Folder, $"{s.DataName}_{part}");

    static string[] AboutLines(ExperimentSettings s) => File.ReadAllLines(FilePath(s, "about.txt"));
}
