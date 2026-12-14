namespace VectorSearch;

/// <summary>
/// Picks the top layer of each new node. Paper, Alg. 1 line 4, in plain characters: l = floor(-ln(unif(0..1)) * mL), with
/// "A simple choice for the optimal mL is 1/ln(M), this corresponds to the skip list parameter p=1/M".
///
/// So a node reaches layer 1 with probability 1/M, layer 2 with 1/M^2, and so on: each layer holds about one
/// node in M of the layer below, as in a skip list.
///
/// Seeded, so the same seed gives the same levels and the same graph (ours: tests and runs repeat).
/// </summary>
public sealed class LevelGenerator
{
    readonly Random random;

    /// <summary>mL = 1 / ln(M).</summary>
    public double Ml { get; }

    public LevelGenerator(int m, int seed)
    {
        if (m < 2) throw new ArgumentOutOfRangeException(nameof(m), m, "Must be at least 2.");
        Ml = 1.0 / Math.Log(m);
        random = new Random(seed);
    }

    public int Next()
    {
        // NextDouble is in [0, 1); 1 - it is in (0, 1], so the log is never of 0.
        double unif = 1.0 - random.NextDouble();
        return (int)Math.Floor(-Math.Log(unif) * Ml);
    }
}
