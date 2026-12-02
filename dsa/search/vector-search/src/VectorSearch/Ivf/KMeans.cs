namespace VectorSearch;

/// <summary>
/// k-means clustering with squared L2. It groups vectors into k clusters, each with a centroid.
/// The IVF index (next step) keeps one list per centroid. Jégou et al. 2011: "a codebook is learned using
/// k-means, producing a quantizer qc, referred to as the coarse quantizer".
///
/// One round = assign every point to its nearest centroid, then move each centroid to the mean of its points.
/// Neither step can raise the total cost (the sum of squared distances to the assigned centroids), so the
/// cost never goes up from one round to the next, apart from float rounding.
///
/// Choices (agreed with the user, 2026-12-02):
/// - Start with k-means++ (Arthur and Vassilvitskii): each next seed is a data point picked with probability
///   proportional to its squared distance to the nearest seed so far.
/// - At most 20 rounds by default; stop early when no point changes cluster. FAISS FAQ: "no consistent
///   improvement of the k-means quantizer beyond 20 iterations".
/// - A cluster left empty gets the point that is farthest from its own centroid (our rule).
/// - The assign step runs in parallel. Each point's nearest centroid does not depend on the others,
///   so the result is the same on every run. Sums for the means run in one fixed order.
/// </summary>
public sealed class KMeans
{
    /// <summary>The k centroids, one row each.</summary>
    public VectorSet Centroids { get; }

    /// <summary>How many assign steps ran.</summary>
    public int Rounds { get; }

    /// <summary>True when the last round changed no point's cluster.</summary>
    public bool Converged { get; }

    /// <summary>Total cost after each assign step: sum of squared distances to the assigned centroid.</summary>
    public IReadOnlyList<double> Costs { get; }

    /// <summary>How many times an empty cluster was given a new centroid.</summary>
    public int EmptyReseeds { get; }

    KMeans(VectorSet centroids, int rounds, bool converged, double[] costs, int emptyReseeds)
    {
        Centroids = centroids;
        Rounds = rounds;
        Converged = converged;
        Costs = costs;
        EmptyReseeds = emptyReseeds;
    }

    /// <summary>Clusters <paramref name="data"/> into k clusters. The same data, k, seed and rounds give the same result.</summary>
    public static KMeans Train(VectorSet data, int k, int seed, int maxRounds = 20)
    {
        ArgumentNullException.ThrowIfNull(data);
        if (k < 1) throw new ArgumentOutOfRangeException(nameof(k), k, "Must be at least 1.");
        // FAISS asserts here too: "n < k: this raises an exception ... because we cannot do anything meaningful".
        if (k > data.Count) throw new ArgumentOutOfRangeException(nameof(k), k, $"Cannot make {k} clusters from {data.Count} points.");
        var seeds = SeedPlusPlus(data, k, new Random(seed));
        return TrainFrom(data, seeds, maxRounds);
    }

    /// <summary>The id of the centroid nearest to <paramref name="vector"/>. On a tie, the lower id.</summary>
    public int Nearest(ReadOnlySpan<float> vector) => Nearest(Centroids, vector, out _);

    /// <summary>
    /// k-means++ seeding. Returns k data point ids. The first is uniform; each next one is picked with
    /// probability proportional to its squared distance to the nearest seed chosen so far.
    /// If every remaining point sits exactly on a seed (fewer distinct points than k), a not-yet-chosen
    /// point is picked uniformly, so there are always k seeds.
    /// </summary>
    internal static int[] SeedPlusPlus(VectorSet data, int k, Random rng)
    {
        int n = data.Count;
        var chosen = new int[k];
        var isChosen = new bool[n];
        chosen[0] = rng.Next(n);
        isChosen[chosen[0]] = true;

        var nearest = new double[n]; // squared distance to the nearest seed so far
        Parallel.For(0, n, i => nearest[i] = Distance.SquaredL2(data[i], data[chosen[0]]));

        for (int c = 1; c < k; c++)
        {
            double total = 0;
            for (int i = 0; i < n; i++) total += nearest[i];

            int pick = -1;
            if (total > 0)
            {
                double target = rng.NextDouble() * total, running = 0;
                for (int i = 0; i < n; i++)
                {
                    if (nearest[i] == 0) continue; // already a seed, or a copy of one
                    running += nearest[i];
                    pick = i;
                    if (running > target) break;
                }
            }
            if (pick < 0)
            {
                int left = n - c, skip = rng.Next(left);
                for (int i = 0; i < n; i++)
                    if (!isChosen[i] && skip-- == 0) { pick = i; break; }
            }

            chosen[c] = pick;
            isChosen[pick] = true;
            int p = pick;
            Parallel.For(0, n, i => nearest[i] = Math.Min(nearest[i], Distance.SquaredL2(data[i], data[p])));
        }
        return chosen;
    }

    /// <summary>Runs the rounds from the given starting points (data ids). Internal so tests can force a case.</summary>
    internal static KMeans TrainFrom(VectorSet data, int[] seedIds, int maxRounds)
    {
        if (maxRounds < 1) throw new ArgumentOutOfRangeException(nameof(maxRounds), maxRounds, "Must be at least 1.");
        var start = new float[seedIds.Length * data.Dimension];
        for (int c = 0; c < seedIds.Length; c++) data[seedIds[c]].CopyTo(start.AsSpan(c * data.Dimension));
        return TrainFrom(data, start, maxRounds);
    }

    /// <summary>Runs the rounds from the given starting centroids (copied, k rows of length d).</summary>
    internal static KMeans TrainFrom(VectorSet data, float[] startCentroids, int maxRounds)
    {
        if (maxRounds < 1) throw new ArgumentOutOfRangeException(nameof(maxRounds), maxRounds, "Must be at least 1.");
        int n = data.Count, d = data.Dimension, k = startCentroids.Length / d;
        var centroids = (float[])startCentroids.Clone();
        var view = new VectorSet(centroids, d); // shares the array, so it sees every update

        var cluster = new int[n];
        var distance = new float[n];
        Array.Fill(cluster, -1);
        var costs = new List<double>();
        int rounds = 0, reseeds = 0;
        bool converged = false;

        var sums = new double[k * d];
        var counts = new int[k];
        while (rounds < maxRounds)
        {
            // Assign step, in parallel. Each point only writes its own slots.
            int changed = 0;
            Parallel.For(0, n, () => 0, (i, _, local) =>
            {
                int best = Nearest(view, data[i], out float score);
                distance[i] = score;
                if (best != cluster[i]) { cluster[i] = best; local++; }
                return local;
            }, local => Interlocked.Add(ref changed, local));
            rounds++;

            double cost = 0;
            for (int i = 0; i < n; i++) cost += distance[i];
            costs.Add(cost);

            if (changed == 0) { converged = true; break; }

            // Update step, in one fixed order so the float result is the same every run.
            Array.Clear(sums);
            Array.Clear(counts);
            for (int i = 0; i < n; i++)
            {
                int c = cluster[i];
                counts[c]++;
                var row = data[i];
                for (int j = 0; j < d; j++) sums[c * d + j] += row[j];
            }
            for (int c = 0; c < k; c++)
            {
                if (counts[c] == 0) continue;
                for (int j = 0; j < d; j++) centroids[c * d + j] = (float)(sums[c * d + j] / counts[c]);
            }

            // Empty clusters: give each one the point farthest from its own centroid (lower id on a tie),
            // and use each point at most once per round.
            for (int c = 0; c < k; c++)
            {
                if (counts[c] != 0) continue;
                int far = -1;
                for (int i = 0; i < n; i++)
                    if (distance[i] > 0 && (far < 0 || distance[i] > distance[far])) far = i;
                if (far < 0) continue; // every point sits exactly on a centroid: nothing better to move to
                data[far].CopyTo(centroids.AsSpan(c * d, d));
                distance[far] = 0;
                reseeds++;
            }
        }
        return new KMeans(view, rounds, converged, costs.ToArray(), reseeds);
    }

    static int Nearest(VectorSet centroids, ReadOnlySpan<float> vector, out float bestScore)
    {
        if (vector.Length != centroids.Dimension)
            throw new ArgumentException($"Vector has length {vector.Length}; centroids have dimension {centroids.Dimension}.", nameof(vector));
        int best = 0;
        bestScore = Distance.SquaredL2(vector, centroids[0]);
        for (int c = 1; c < centroids.Count; c++)
        {
            float score = Distance.SquaredL2(vector, centroids[c]);
            if (score < bestScore) { best = c; bestScore = score; } // strict, so a tie keeps the lower id
        }
        return best;
    }
}
