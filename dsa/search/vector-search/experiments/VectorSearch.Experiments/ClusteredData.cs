using System.Diagnostics;

namespace VectorSearch.Experiments;

/// <summary>
/// Generates our second dataset: 1,000,000 base vectors, 100,000 learn vectors and 10,000 queries, 128 numbers
/// each like SIFT1M, drawn from 1,000 Gaussian clusters of uneven size. Writes them in the TEXMEX format with an
/// answer key by exact search, so the IVF and HNSW experiments read it exactly as they read SIFT1M.
///
/// Our choices, not taken from a source:
///   Cluster sizes follow Zipf weights 1/(rank + 1): a few big clusters and a long tail of small ones, which
///   leaves IVF with lists of very different lengths. Queries pick clusters with the same weights.
///   Centres are standard normal in every coordinate; a point is its centre plus <c>spread</c> times standard
///   normal noise. The spread sets how much the clusters overlap; the about file reports the result as the
///   share of each query's true 10 nearest that come from the query's own cluster.
///   Base, learn and queries are separate draws from one seeded stream: no query is a copy of a base vector.
/// Limit, stated in the about file: Gaussian clusters are a model, not real embeddings.
/// </summary>
public static class ClusteredData
{
    public const string Name = "clustered";
    public const int Dimension = 128, Clusters = 1000, BaseCount = 1_000_000, LearnCount = 100_000, QueryCount = 10_000;

    /// <summary>Answer-key width, as in SIFT1M's shipped ground truth.</summary>
    public const int TruthWidth = 100;

    /// <summary>
    /// Picked with a 1M probe, 1,000 queries: spread 1.5, 2, 2.5, 3 put 94.5 %, 67.0 %, 42.9 %, 28.5 % of each query's
    /// true 10 nearest in its own cluster. 1.5 keeps the clusters clear with some overlap at the edges.
    /// </summary>
    public const double DefaultSpread = 1.5;

    /// <summary>The drawn vectors and the cluster each base vector and query came from.</summary>
    public sealed record Sample(VectorSet Base, VectorSet Learn, VectorSet Queries, int[] BaseCluster, int[] QueryCluster);

    /// <summary>Writes clustered_{base,learn,query}.fvecs, clustered_groundtruth.ivecs and clustered_about.txt into the data folder.</summary>
    public static int Generate(ExperimentSettings s)
    {
        double spread = s.Arg("--spread") is { } text ? double.Parse(text) : DefaultSpread;
        int baseCount = s.BaseLimit == int.MaxValue ? BaseCount : s.BaseLimit;
        int queryCount = s.Quick ? 1000 : QueryCount;
        var clock = Stopwatch.StartNew();

        var sample = Draw(baseCount, LearnCount, queryCount, Dimension, Clusters, spread, ExperimentSettings.Seed);
        var truth = AnswerKey.Compute(sample.Base, sample.Queries, TruthWidth);
        double sameCluster = SameClusterShare(sample, truth, ExperimentSettings.K);

        Directory.CreateDirectory(s.Folder);
        string File(string part) => Path.Combine(s.Folder, $"{Name}_{part}");
        Texmex.WriteFvecs(File("base.fvecs"), sample.Base);
        Texmex.WriteFvecs(File("learn.fvecs"), sample.Learn);
        Texmex.WriteFvecs(File("query.fvecs"), sample.Queries);
        Texmex.WriteIvecs(File("groundtruth.ivecs"), truth);

        int[] sizes = new int[Clusters];
        foreach (int c in sample.BaseCluster) sizes[c]++;
        string about =
            $"Clustered (generated, seed {ExperimentSettings.Seed})\n" +
            $"Generated: {Clusters:N0} Gaussian clusters in {Dimension} dimensions, Zipf sizes 1/(rank + 1) " +
            $"(largest {sizes.Max():N0}, smallest {sizes.Min():N0} base vectors), spread {spread}; " +
            $"{sameCluster:P1} of each query's true {ExperimentSettings.K} nearest come from its own cluster. " +
            "A model, not real embeddings.\n";
        System.IO.File.WriteAllText(File("about.txt"), about);
        ChildRunner.Log($"generated {baseCount:N0} base, {LearnCount:N0} learn, {queryCount:N0} queries in {clock.Elapsed.TotalSeconds:F0} s; {about.Split('\n')[1]}");
        return 0;
    }

    /// <summary>Base, then learn, then queries, from one seeded stream.</summary>
    internal static Sample Draw(int baseCount, int learnCount, int queryCount, int d, int clusters, double spread, int seed)
    {
        var r = new Random(seed);
        var centres = new double[clusters * d];
        for (int i = 0; i < centres.Length; i++) centres[i] = StandardNormal(r);

        var cumulative = new double[clusters];
        double total = 0;
        for (int c = 0; c < clusters; c++) cumulative[c] = total += 1.0 / (c + 1);

        (VectorSet Set, int[] Cluster) DrawSet(int count)
        {
            var values = new float[count * d];
            var cluster = new int[count];
            for (int i = 0; i < count; i++)
            {
                int c = Array.BinarySearch(cumulative, r.NextDouble() * total);
                c = c < 0 ? ~c : c;
                cluster[i] = c;
                for (int j = 0; j < d; j++) values[i * d + j] = (float)(centres[c * d + j] + spread * StandardNormal(r));
            }
            return (new VectorSet(values, d), cluster);
        }

        var (baseSet, baseCluster) = DrawSet(baseCount);
        var (learn, _) = DrawSet(learnCount);
        var (queries, queryCluster) = DrawSet(queryCount);
        return new Sample(baseSet, learn, queries, baseCluster, queryCluster);
    }

    /// <summary>Of each query's true k nearest, the share that come from the query's own cluster, over all queries.</summary>
    internal static double SameClusterShare(Sample sample, IdRows truth, int k)
    {
        long same = 0;
        for (int q = 0; q < sample.Queries.Count; q++)
            foreach (int id in truth[q][..k])
                if (sample.BaseCluster[id] == sample.QueryCluster[q]) same++;
        return same / (double)(sample.Queries.Count * k);
    }

    /// <summary>Box-Muller: a standard normal from two uniforms.</summary>
    static double StandardNormal(Random r) => Math.Sqrt(-2 * Math.Log(1 - r.NextDouble())) * Math.Cos(2 * Math.PI * r.NextDouble());
}
