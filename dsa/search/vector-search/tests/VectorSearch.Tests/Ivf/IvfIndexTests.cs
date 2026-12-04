using VectorSearch;

namespace VectorSearch.Tests;

public class IvfIndexTests
{
    // The seven-point example: A(1,1) B(2,1) C(1,2) G(4,4) D(8,8) E(9,8) F(8,9), ids 0..6.
    static readonly VectorSet SevenPoints = new([1, 1, 2, 1, 1, 2, 4, 4, 8, 8, 9, 8, 8, 9], 2);
    const int A = 0, B = 1, C = 2, G = 3, D = 4, E = 5, F = 6;

    /// <summary>k-means started from A and D: lists {A,B,C,G} with centroid (2,2) and {D,E,F} with centroid (8.33,8.33).</summary>
    static IvfIndex SevenPointIndex()
    {
        var km = KMeans.TrainFrom(SevenPoints, [A, D], maxRounds: 20);
        return IvfIndex.Build(SevenPoints, km, Metric.SquaredL2);
    }

    [Fact]
    public void SevenPointExampleListsAreAsTraced()
    {
        var index = SevenPointIndex();
        Assert.Equal(2, index.ListCount);
        Assert.Equal([2f, 2f], index.Centroids[0].ToArray());
        Assert.Equal([A, B, C, G], index.IdsInList(0).ToArray());
        Assert.Equal([D, E, F], index.IdsInList(1).ToArray());
    }

    [Fact]
    public void SevenPointExampleOneProbeMissesGTwoProbesFindIt()
    {
        var index = SevenPointIndex();
        // q = (5.5,5.5) is nearer centroid 1 (16.1) than centroid 0 (24.5), so one probe scans {D,E,F} only.
        var one = index.Search([5.5f, 5.5f], 1, nprobe: 1, out int scannedOne);
        Assert.Equal([new Neighbor(D, 12.5f)], one);   // wrong: the true nearest is G
        Assert.Equal(3, scannedOne);

        var two = index.Search([5.5f, 5.5f], 1, nprobe: 2, out int scannedTwo);
        Assert.Equal([new Neighbor(G, 4.5f)], two);    // right
        Assert.Equal(7, scannedTwo);
    }

    [Fact]
    public void ListsAreRankedByL2NotByDot()
    {
        // q = (1,1). By L2, centroid 0 (2,2) is nearer: 2 vs 107.6. By dot, centroid 1 (8.33,8.33) would win:
        // 16.7 vs 4. Lists were filled by L2, so they must be ranked by L2: one probe scans {A,B,C,G} and finds A.
        var result = SevenPointIndex().Search([1f, 1f], 1, nprobe: 1);
        Assert.Equal([new Neighbor(A, 0f)], result);
    }

    [Fact]
    public void FewerThanKWhenTheScannedListsAreSmall()
    {
        var result = SevenPointIndex().Search([5.5f, 5.5f], 5, nprobe: 1);
        Assert.Equal([D, E, F], result.Select(n => n.Id));
    }

    [Fact]
    public void EveryVectorIsInExactlyOneListTheListOfItsNearestCentroid()
    {
        var rng = new Random(1);
        var data = new VectorSet(DistanceTests.Floats(rng, 2000 * 12), 12);
        var km = KMeans.Train(data, 25, seed: 3);
        var index = IvfIndex.Build(data, km, Metric.SquaredL2);

        var seen = new int[data.Count];
        int total = 0;
        for (int list = 0; list < index.ListCount; list++)
        {
            var listIds = index.IdsInList(list).ToArray();
            Assert.Equal(index.ListSize(list), listIds.Length);
            Assert.True(listIds.SequenceEqual(listIds.Order()), "ids keep their order inside a list");
            foreach (int id in listIds)
            {
                seen[id]++;
                Assert.Equal(list, km.Nearest(data[id]));
            }
            total += listIds.Length;
        }
        Assert.Equal(data.Count, total);
        Assert.All(seen, count => Assert.Equal(1, count));
    }

    [Fact]
    public void AllListsGiveExactlyTheBruteForceResult()
    {
        // FAISS: "Setting nprobe = nlist gives the same result as the brute-force search". With our tie rule
        // the match is item by item, scores included.
        var rng = new Random(2);
        for (int trial = 0; trial < 40; trial++)
        {
            int d = rng.Next(1, 24), n = rng.Next(1, 600), lists = rng.Next(1, Math.Min(n, 30) + 1), k = rng.Next(1, 30);
            bool dot = trial % 2 == 1;
            var raw = DistanceTests.Floats(rng, n * d);
            if (dot) Normalize(raw, d);
            var data = new VectorSet(raw, d);
            var metric = dot ? Metric.Dot : Metric.SquaredL2;
            var index = IvfIndex.Build(data, KMeans.Train(data, lists, seed: trial), metric);
            var exact = new ExactSearch(data, metric);

            for (int q = 0; q < 5; q++)
            {
                var query = DistanceTests.Floats(rng, d);
                if (dot) Normalize(query, d);
                var got = index.Search(query, k, nprobe: lists, out int scanned);
                Assert.Equal(exact.Search(query, k), got);
                Assert.Equal(n, scanned);
                Assert.Equal(got, index.Search(query, k, nprobe: lists + 100)); // capped at nlist
            }
        }
    }

    [Fact]
    public void RecallNeverDropsAsNprobeGrows()
    {
        // More lists scanned means a superset of candidates, so a true neighbour once found stays found.
        var rng = new Random(3);
        var data = new VectorSet(DistanceTests.Floats(rng, 3000 * 8), 8);
        const int lists = 20, k = 10;
        var index = IvfIndex.Build(data, KMeans.Train(data, lists, seed: 5), Metric.SquaredL2);
        var exact = new ExactSearch(data, Metric.SquaredL2);

        for (int q = 0; q < 30; q++)
        {
            var query = DistanceTests.Floats(rng, 8);
            var truth = exact.Search(query, k).Select(n => n.Id).ToHashSet();
            int previous = -1, previousScanned = -1;
            for (int nprobe = 1; nprobe <= lists; nprobe++)
            {
                var found = index.Search(query, k, nprobe, out int scanned).Count(n => truth.Contains(n.Id));
                Assert.True(found >= previous);
                Assert.True(scanned >= previousScanned);
                previous = found;
                previousScanned = scanned;
            }
            Assert.Equal(k, previous);
        }
    }

    [Fact]
    public void ScannedIsTheSizeOfTheProbedLists()
    {
        var index = SevenPointIndex();
        index.Search([0f, 0f], 1, nprobe: 1, out int scanned);
        Assert.Equal(index.ListSize(0), scanned); // (0,0) is nearest centroid 0
    }

    [Fact]
    public void FitsTheSharedInterface()
    {
        var rng = new Random(4);
        var data = new VectorSet(DistanceTests.Floats(rng, 500 * 6), 6);
        var index = IvfIndex.Build(data, KMeans.Train(data, 8, seed: 1), Metric.SquaredL2);
        IVectorIndex exact = new ExactSearch(data, Metric.SquaredL2);
        IVectorIndex all = index.WithProbes(8), one = index.WithProbes(1);
        var query = DistanceTests.Floats(rng, 6);
        Assert.Equal(6, all.Dimension);
        Assert.Equal(exact.Search(query, 7), all.Search(query, 7));
        Assert.Equal(index.Search(query, 7, 1), one.Search(query, 7));
    }

    [Fact]
    public void BadInputsAreRejected()
    {
        var index = SevenPointIndex();
        Assert.Throws<ArgumentOutOfRangeException>(() => index.Search([1, 1], 0, 1));
        Assert.Equal("nprobe", Assert.Throws<ArgumentOutOfRangeException>(() => index.Search([1, 1], 1, 0)).ParamName);
        Assert.Throws<ArgumentException>(() => index.Search([1, 1, 1], 1, 1));
        Assert.Throws<ArgumentException>(() => index.Search([float.NaN, 1], 1, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => index.WithProbes(0));
        Assert.Throws<ArgumentNullException>(() => IvfIndex.Build(null!, KMeans.Train(SevenPoints, 2, 1), Metric.SquaredL2));
        Assert.Throws<ArgumentNullException>(() => IvfIndex.Build(SevenPoints, null!, Metric.SquaredL2));
        Assert.Throws<ArgumentOutOfRangeException>(() => IvfIndex.Build(SevenPoints, KMeans.Train(SevenPoints, 2, 1), (Metric)99));

        var other = new VectorSet([1, 2, 3, 4, 5, 6], 3);
        Assert.Throws<ArgumentException>(() => IvfIndex.Build(SevenPoints, KMeans.Train(other, 1, 1), Metric.SquaredL2));
    }

    [Fact]
    public void DotNeedsUnitLengthDataAndQuery()
    {
        // Not unit length: rejected at build.
        Assert.Throws<ArgumentException>(() => IvfIndex.Build(SevenPoints, KMeans.Train(SevenPoints, 2, 1), Metric.Dot));

        var unit = new VectorSet([1, 0, 0, 1, 0.6f, 0.8f], 2);
        var index = IvfIndex.Build(unit, KMeans.Train(unit, 2, 1), Metric.Dot);
        Assert.Throws<ArgumentException>(() => index.Search([2, 0], 1, 1)); // query not unit length
        Assert.Equal(0, index.Search([1, 0], 1, 2)[0].Id);                 // dot 1 beats 0.6 and 0
    }

    [Fact]
    public void ConcurrentSearchesMatchSequentialOnes()
    {
        var rng = new Random(5);
        var data = new VectorSet(DistanceTests.Floats(rng, 4000 * 16), 16);
        var index = IvfIndex.Build(data, KMeans.Train(data, 30, seed: 2), Metric.SquaredL2);
        var queries = Enumerable.Range(0, 64).Select(_ => DistanceTests.Floats(rng, 16)).ToArray();
        var sequential = queries.Select(q => index.Search(q, 10, 4)).ToArray();
        var parallel = new Neighbor[queries.Length][];
        Parallel.For(0, queries.Length, i => parallel[i] = index.Search(queries[i], 10, 4));
        Assert.Equal(sequential, parallel);
    }

    static void Normalize(float[] rows, int d)
    {
        for (int start = 0; start < rows.Length; start += d)
        {
            var row = rows.AsSpan(start, d);
            float length = MathF.Sqrt(Distance.Dot(row, row));
            if (length == 0) { row[0] = 1; continue; }
            for (int j = 0; j < d; j++) row[j] /= length;
        }
    }
}
