using VectorSearch.Experiments;

namespace VectorSearch.Tests;

/// <summary>The generated dataset, on small draws. Only <see cref="Generated_files_read_back_like_SIFT"/> writes files.</summary>
public class ClusteredDataTests
{
    [Fact]
    public void The_same_seed_draws_the_same_data()
    {
        var a = ClusteredData.Draw(500, 50, 20, 8, 10, 1.0, seed: 3);
        var b = ClusteredData.Draw(500, 50, 20, 8, 10, 1.0, seed: 3);
        var c = ClusteredData.Draw(500, 50, 20, 8, 10, 1.0, seed: 4);
        Assert.Equal(a.Base[499].ToArray(), b.Base[499].ToArray());
        Assert.Equal(a.Queries[19].ToArray(), b.Queries[19].ToArray());
        Assert.Equal(a.BaseCluster, b.BaseCluster);
        Assert.NotEqual(a.Base[0].ToArray(), c.Base[0].ToArray());
    }

    [Fact]
    public void Sets_have_the_asked_sizes_and_no_query_copies_a_base_vector()
    {
        var s = ClusteredData.Draw(2000, 300, 100, 16, 20, 1.0, seed: 1);
        Assert.Equal((2000, 300, 100, 16), (s.Base.Count, s.Learn.Count, s.Queries.Count, s.Base.Dimension));
        var baseRows = Enumerable.Range(0, s.Base.Count).Select(i => string.Join(',', s.Base[i].ToArray())).ToHashSet();
        for (int q = 0; q < s.Queries.Count; q++) Assert.DoesNotContain(string.Join(',', s.Queries[q].ToArray()), baseRows);
    }

    [Fact]
    public void Cluster_sizes_follow_the_Zipf_weights()
    {
        // Weights 1/(rank + 1) over 10 clusters: the first gets 1/H(10) = 34.1 %, the last a tenth of that.
        const int n = 20_000, clusters = 10;
        var s = ClusteredData.Draw(n, 0, 0, 4, clusters, 1.0, seed: 1);
        double h = Enumerable.Range(1, clusters).Sum(i => 1.0 / i);
        for (int c = 0; c < clusters; c++)
        {
            double share = s.BaseCluster.Count(x => x == c) / (double)n;
            Assert.InRange(share, 1.0 / (c + 1) / h - 0.015, 1.0 / (c + 1) / h + 0.015);
        }
    }

    [Fact]
    public void The_spread_sets_how_often_true_neighbours_share_the_query_cluster()
    {
        double Share(double spread)
        {
            var s = ClusteredData.Draw(3000, 0, 200, 32, 20, spread, seed: 1);
            return ClusteredData.SameClusterShare(s, AnswerKey.Compute(s.Base, s.Queries, 10), 10);
        }
        double tight = Share(0.2), loose = Share(20);
        Assert.Equal(1.0, tight);
        Assert.True(loose < 0.6, $"loose clusters: {loose:P1} of true neighbours in the query's own cluster");
    }

    [Fact]
    public void Generated_files_read_back_like_SIFT()
    {
        string folder = Path.Combine(Path.GetTempPath(), $"vs-clustered-{Guid.NewGuid():N}");
        try
        {
            var settings = ExperimentSettings.Parse([folder, "--part", "generate", "--n", "2000", "--quick", "--out", Path.Combine(folder, "out")])!;
            Assert.Equal(0, ClusteredData.Generate(settings));

            string F(string part) => Path.Combine(folder, $"clustered_{part}");
            var baseSet = Texmex.ReadFvecs(F("base.fvecs"));
            var queries = Texmex.ReadFvecs(F("query.fvecs"));
            var truth = Texmex.ReadIvecs(F("groundtruth.ivecs"));
            Assert.Equal((2000, 128), (baseSet.Count, baseSet.Dimension));
            Assert.Equal(ClusteredData.LearnCount, Texmex.Shape(F("learn.fvecs")).Rows);
            Assert.Equal((1000, ClusteredData.TruthWidth), (queries.Count, truth.Width));

            // The answer key on disk is exact search over the vectors on disk. A round trip: the key is recomputed
            // with the same AnswerKey.Compute that wrote it, so this checks the files, not the answer key itself.
            var again = AnswerKey.Compute(baseSet, queries, ClusteredData.TruthWidth);
            for (int q = 0; q < queries.Count; q++) Assert.Equal(again[q].ToArray(), truth[q].ToArray());

            var about = File.ReadAllLines(F("about.txt"));
            Assert.StartsWith("Clustered (generated, seed 1)", about[0]);
            Assert.Contains("spread 1.5", about[1]);
        }
        finally { if (Directory.Exists(folder)) Directory.Delete(folder, recursive: true); }
    }
}
