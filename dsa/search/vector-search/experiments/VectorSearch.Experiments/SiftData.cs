namespace VectorSearch.Experiments;

/// <summary>Loads SIFT1M (TEXMEX) from the folder the settings name, with the matching answer key.</summary>
public sealed record SiftData(VectorSet? Learn, VectorSet Base, VectorSet Queries, IdRows Truth)
{
    /// <summary>
    /// Base vectors up to the settings' limit; queries all 10,000 (quick: 1,000). The shipped ground truth is
    /// for all 1,000,000 base vectors; on a slice the answer key is computed by exact search instead.
    /// </summary>
    public static SiftData Load(ExperimentSettings s, bool withLearn)
    {
        var learn = withLearn ? Texmex.ReadFvecs(Path.Combine(s.Folder, "sift_learn.fvecs")) : null;
        var baseSet = Texmex.ReadFvecs(Path.Combine(s.Folder, "sift_base.fvecs"), s.BaseLimit);
        var queries = Texmex.ReadFvecs(Path.Combine(s.Folder, "sift_query.fvecs"), s.Quick ? 1000 : int.MaxValue);
        var truth = baseSet.Count == 1_000_000
            ? Texmex.ReadIvecs(Path.Combine(s.Folder, "sift_groundtruth.ivecs"), queries.Count)
            : AnswerKey.Compute(baseSet, queries, ExperimentSettings.K);
        return new SiftData(learn, baseSet, queries, truth);
    }
}
