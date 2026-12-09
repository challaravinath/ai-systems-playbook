using VectorSearch.Experiments;

namespace VectorSearch.Tests;

/// <summary>One target of the IVF vs HNSW comparison, end to end on a small generated dataset in a temp folder.</summary>
public class HeadToHeadTests
{
    [Fact]
    public void Both_indexes_are_rebuilt_at_their_picked_settings_and_re_measured()
    {
        string folder = Path.Combine(Path.GetTempPath(), $"vs-h2h-{Guid.NewGuid():N}");
        try
        {
            Directory.CreateDirectory(folder);
            var sample = ClusteredData.Draw(2000, 300, 300, 8, 10, 1.0, seed: 1);
            string F(string part) => Path.Combine(folder, $"tiny_{part}");
            Texmex.WriteFvecs(F("base.fvecs"), sample.Base);
            Texmex.WriteFvecs(F("learn.fvecs"), sample.Learn);
            Texmex.WriteFvecs(F("query.fvecs"), sample.Queries);
            Texmex.WriteIvecs(F("groundtruth.ivecs"), AnswerKey.Compute(sample.Base, sample.Queries, 10));
            File.WriteAllText(F("about.txt"), "Tiny (test)\nSmall clusters.\n");

            // Sweeps: IVF probing every list (exact, so recall 1); a slower IVF row that must lose; one HNSW row.
            File.WriteAllLines(Path.Combine(folder, "results-tiny.csv"),
            [
                "nlist,nprobe,recall_at_10,scanned_pct,ms_contiguous,spread_contiguous,ms_ids_only,spread_ids_only,time_status",
                "4,4,1.0000,100.000,0.0500,0.0100,0.0600,0.0100,ok",
                "8,8,1.0000,100.000,0.0900,0.0100,0.1000,0.0100,ok",
            ]);
            File.WriteAllLines(Path.Combine(folder, "results-hnsw-tiny.csv"),
            [
                "m,ef_construction,ef_search,recall_at_10,distances_per_query,ms_mean,ms_p50,ms_p95,ms_p99,spread_mean,ns_per_distance",
                "8,50,64,0.9990,300.0,0.0100,0.0100,0.0100,0.0100,0.0100,30.0",
            ]);

            var s = ExperimentSettings.Parse([folder, "--data", "tiny", "--quick", "--out", Path.Combine(folder, "out"), "--sweeps", folder])!;
            Directory.CreateDirectory(s.PartsDir);
            Assert.Equal(0, HeadToHead.RunTarget(s, 0.95));

            var rows = File.ReadAllLines(Path.Combine(s.PartsDir, "compare-0.95.csv")).Skip(1).Select(l => l.Split(',')).ToArray();
            Assert.Equal(["IVF", "HNSW"], rows.Select(r => r[0]));
            Assert.Equal(["nlist 4; nprobe 4", "M 8; efC 50; efSearch 64"], rows.Select(r => r[1]));
            Assert.Equal(1.0, double.Parse(rows[0][2]));                 // every list probed: exact
            Assert.Equal(4 + 2000, double.Parse(rows[0][3]));            // 4 centroids + every vector
            Assert.InRange(double.Parse(rows[1][2]), 0.9, 1.0);          // re-measured, not copied from the sweep
            Assert.All(rows, r => Assert.True(double.Parse(r[4]) > 0 && double.Parse(r[7]) >= double.Parse(r[5])));  // mean > 0, p99 >= p50
        }
        finally { if (Directory.Exists(folder)) Directory.Delete(folder, recursive: true); }
    }
}
