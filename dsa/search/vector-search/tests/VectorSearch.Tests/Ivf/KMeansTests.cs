using VectorSearch;

namespace VectorSearch.Tests;

public class KMeansTests
{
    /// <summary>`perBlob` points scattered by at most `spread` around each centre.</summary>
    static VectorSet Blobs(Random rng, float[][] centres, int perBlob, float spread)
    {
        int d = centres[0].Length;
        var data = new float[centres.Length * perBlob * d];
        int at = 0;
        foreach (var centre in centres)
            for (int p = 0; p < perBlob; p++)
                for (int j = 0; j < d; j++)
                    data[at++] = centre[j] + (float)((rng.NextDouble() * 2 - 1) * spread);
        return new VectorSet(data, d);
    }

    [Fact]
    public void WellSeparatedBlobsComeOutExactly()
    {
        var rng = new Random(1);
        float[][] centres = [[0, 0], [100, 0], [0, 100], [100, 100]];
        var data = Blobs(rng, centres, perBlob: 50, spread: 1);
        for (int seed = 0; seed < 20; seed++)
        {
            var km = KMeans.Train(data, 4, seed);
            Assert.True(km.Converged);
            // Points of one blob all share a cluster, and different blobs get different clusters.
            var clusterOfBlob = Enumerable.Range(0, 4).Select(b => km.Nearest(data[b * 50])).ToArray();
            Assert.Equal(4, clusterOfBlob.Distinct().Count());
            for (int i = 0; i < data.Count; i++)
                Assert.Equal(clusterOfBlob[i / 50], km.Nearest(data[i]));
        }
    }

    [Fact]
    public void AtConvergenceEveryPointIsInItsNearestClusterAndEachCentroidIsTheMean()
    {
        var rng = new Random(2);
        var data = new VectorSet(DistanceTests.Floats(rng, 600 * 8), 8);
        var km = KMeans.Train(data, 6, seed: 7, maxRounds: 200);
        Assert.True(km.Converged);

        var sums = new double[6, 8];
        var counts = new int[6];
        for (int i = 0; i < data.Count; i++)
        {
            int c = km.Nearest(data[i]);
            counts[c]++;
            for (int j = 0; j < 8; j++) sums[c, j] += data[i][j];
        }
        for (int c = 0; c < 6; c++)
        {
            Assert.True(counts[c] > 0);
            for (int j = 0; j < 8; j++)
                Assert.Equal(sums[c, j] / counts[c], km.Centroids[c][j], 1e-5); // float rounding of the mean
        }
    }

    [Fact]
    public void CostNeverGoesUp()
    {
        // Each step can only lower the cost. Float rounding of the means can add a hair, so allow
        // one part in a million.
        var rng = new Random(3);
        for (int trial = 0; trial < 30; trial++)
        {
            int d = rng.Next(1, 20), n = rng.Next(20, 400), k = rng.Next(1, 16);
            var data = new VectorSet(DistanceTests.Floats(rng, n * d), d);
            var km = KMeans.Train(data, k, seed: trial, maxRounds: 50);
            for (int r = 1; r < km.Costs.Count; r++)
                Assert.True(km.Costs[r] <= km.Costs[r - 1] * (1 + 1e-6), $"trial {trial} round {r}");
        }
    }

    [Fact]
    public void SameSeedGivesTheSameResult()
    {
        var rng = new Random(4);
        var data = new VectorSet(DistanceTests.Floats(rng, 3000 * 16), 16);
        var a = KMeans.Train(data, 20, seed: 11);
        var b = KMeans.Train(data, 20, seed: 11);
        Assert.Equal(a.Rounds, b.Rounds);
        Assert.Equal(a.Costs, b.Costs);
        for (int c = 0; c < 20; c++) Assert.True(a.Centroids[c].SequenceEqual(b.Centroids[c]));
    }

    [Fact]
    public void StopsAtMaxRounds()
    {
        var rng = new Random(5);
        var data = new VectorSet(DistanceTests.Floats(rng, 2000 * 4), 4);
        var km = KMeans.Train(data, 30, seed: 1, maxRounds: 2);
        Assert.Equal(2, km.Rounds);
        Assert.False(km.Converged);
        Assert.InRange(KMeans.Train(data, 30, seed: 1).Rounds, 1, 20); // default cap is 20
    }

    [Fact]
    public void KEqualToNGivesEachPointItsOwnCluster()
    {
        var data = new VectorSet([0, 0, 1, 0, 0, 1, 5, 5], 2);
        var km = KMeans.Train(data, 4, seed: 3);
        Assert.Equal(0.0, km.Costs[^1]);
        Assert.Equal(4, Enumerable.Range(0, 4).Select(i => km.Nearest(data[i])).Distinct().Count());
    }

    [Fact]
    public void BadArgumentsAreRejected()
    {
        var data = new VectorSet([0, 0, 1, 1], 2);
        Assert.Throws<ArgumentOutOfRangeException>(() => KMeans.Train(data, 0, seed: 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => KMeans.Train(data, 3, seed: 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => KMeans.Train(data, 1, seed: 1, maxRounds: 0));
        Assert.Throws<ArgumentNullException>(() => KMeans.Train(null!, 1, seed: 1));
        Assert.Throws<ArgumentException>(() => KMeans.Train(data, 1, seed: 1).Nearest([1, 2, 3]));
    }

    [Fact]
    public void EmptyClusterGetsTheFarthestPoint()
    {
        // Points p0(0,0) p1(1,0) p2(2,0) p3(10,0). Start: c0(0,0) c1(1,0) c2(1000,1000), far from everything.
        // Round 1: p0 to c0; p1 p2 p3 to c1. Cost 0+0+1+81 = 82. c1 = mean = (4.33,0). c2 is empty, so it
        //          gets the point farthest from its centroid: p3 (81). c2 = (10,0).
        // Round 2: p0 p1 p2 to c0; p3 to c2. Cost 0+1+4+0 = 5. c0 = (1,0). Now c1 is empty: the farthest
        //          point is p2 (4). c1 = (2,0).
        // Round 3: p0 p1 to c0; p2 to c1; p3 to c2. Cost 1+0+0+0 = 1. c0 = (0.5,0).
        // Round 4: nothing moves. Cost 0.25+0.25+0+0 = 0.5. Converged.
        var data = new VectorSet([0, 0, 1, 0, 2, 0, 10, 0], 2);
        var km = KMeans.TrainFrom(data, new float[] { 0, 0, 1, 0, 1000, 1000 }, maxRounds: 50);
        Assert.Equal(2, km.EmptyReseeds);
        Assert.True(km.Converged);
        Assert.Equal(4, km.Rounds);
        Assert.Equal([82.0, 5.0, 1.0, 0.5], km.Costs);
        Assert.Equal([0.5f, 0f], km.Centroids[0].ToArray());
        Assert.Equal([2f, 0f], km.Centroids[1].ToArray());
        Assert.Equal([10f, 0f], km.Centroids[2].ToArray());
    }

    [Fact]
    public void FewerDistinctPointsThanKDoesNotHang()
    {
        // 6 points but only 2 distinct values; k = 4 must still finish.
        var data = new VectorSet([1, 1, 1, 1, 1, 1, 5, 5, 5, 5, 5, 5], 2);
        var km = KMeans.Train(data, 4, seed: 2, maxRounds: 20);
        Assert.Equal(0.0, km.Costs[^1]);
        Assert.True(km.Converged, $"stopped by the round limit after {km.Rounds} rounds");   // it stops by itself
    }

    [Fact]
    public void PlusPlusSeedsAreDistinctDataPointsAndSpreadOut()
    {
        // Two tight blobs 1000 apart: once one seed is in a blob, the other blob's points are about a million
        // times more likely, so the second seed lands in the other blob.
        var rng = new Random(6);
        var data = Blobs(rng, [[0, 0], [1000, 1000]], perBlob: 100, spread: 1);
        for (int seed = 0; seed < 100; seed++)
        {
            var ids = KMeans.SeedPlusPlus(data, 2, new Random(seed));
            Assert.NotEqual(ids[0] / 100, ids[1] / 100);
        }
        var many = KMeans.SeedPlusPlus(data, 50, new Random(1));
        Assert.Equal(50, many.Distinct().Count());
        Assert.All(many, id => Assert.InRange(id, 0, data.Count - 1));
    }

    [Fact]
    public void NearestBreaksTiesToTheLowerId()
    {
        var data = new VectorSet([0, 0, 2, 0], 2);
        var km = KMeans.Train(data, 2, seed: 1);
        // The centroids are the two points, in some order. (1,0) is exactly halfway, so id 0 must win.
        Assert.Equal(0, km.Nearest([1, 0]));
    }
}
