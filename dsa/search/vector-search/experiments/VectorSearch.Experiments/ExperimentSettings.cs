namespace VectorSearch.Experiments;

/// <summary>
/// The command line of the experiments program, parsed once. Every run part reads its settings from here and
/// child processes get the same settings back through <see cref="ChildArgs"/>.
///
///   &lt;data folder&gt; [--data name] [--out dir] [--machine "cpu name"] [--quick] [--index hnsw]
///   [--configs "16:100,32:200"] [--n N] [--part ...]
/// --data picks the files {name}_*.fvecs in the folder (default sift, see <see cref="Dataset"/>).
/// </summary>
public sealed class ExperimentSettings
{
    public const int K = 10, Seed = 1, WarmUp = 50, Repeats = 3;
    public const double SpreadLimit = 0.10, SameWorkLimit = 0.20;

    /// <summary>efSearch values every HNSW build is searched with.</summary>
    public static readonly int[] EfSearches = [10, 16, 32, 64, 128, 256, 512];

    /// <summary>Default HNSW build settings: every M in 8, 16, 32 with every efConstruction in 100, 200.</summary>
    public static readonly (int M, int EfC)[] DefaultHnswConfigs = [(8, 100), (8, 200), (16, 100), (16, 200), (32, 100), (32, 200)];

    readonly string[] args;

    public string Folder { get; }

    /// <summary>Which dataset in the folder; reports for anything but SIFT1M get its name in their file names.</summary>
    public string DataName { get; }
    public string OutDir { get; }
    public string Machine { get; }
    public bool Quick { get; }
    public bool Hnsw { get; }

    /// <summary>Use only the first BaseLimit base vectors; int.MaxValue = all.</summary>
    public int BaseLimit { get; }
    public (int M, int EfC)[] HnswConfigs { get; }

    /// <summary>Which part to run: a driver, or one part a driver started in a child process.</summary>
    public string Mode { get; }

    public int[] Nlists => Quick ? [256] : [256, 512, 1024, 2048];
    public int TimedQueries => Quick ? 200 : 1000;
    public string PartsDir => Path.Combine(OutDir, "parts");

    /// <summary>"" for SIFT1M (results.md, results-hnsw.md as before), "-name" for any other dataset.</summary>
    public string ResultsSuffix => DataName == Dataset.Sift ? "" : $"-{DataName}";

    ExperimentSettings(string[] args)
    {
        this.args = args;
        Folder = args[0];
        DataName = Arg("--data") ?? Dataset.Sift;
        if (!DataName.All(char.IsAsciiLetterOrDigit)) throw new ArgumentException($"--data must be letters and digits only, got \"{DataName}\".");
        OutDir = Arg("--out") ?? Path.Combine(AppContext.BaseDirectory, "results");
        Machine = Arg("--machine") ?? "not given";
        Quick = args.Contains("--quick");
        Hnsw = Arg("--index") == "hnsw";
        BaseLimit = Arg("--n") is { } n ? int.Parse(n) : int.MaxValue;
        HnswConfigs = Arg("--configs") is { } c ? ParseConfigs(c) : DefaultHnswConfigs;
        Mode = Arg("--part") ?? (Hnsw ? "hnsw-driver" : "driver");
    }

    /// <summary>Null when the command line has no data folder.</summary>
    public static ExperimentSettings? Parse(string[] args) => args.Length < 1 || args[0].StartsWith("--") ? null : new(args);

    public const string Usage =
        "usage: <data folder> [--data name] [--out dir] [--machine name] [--quick] [--index hnsw] [--configs \"M:efC,...\"] [--n N]\n" +
        "       [--part generate [--spread S] | compare --sweeps <folder> | difficulty | scan-order [--nlist N]]\n" +
        "Results go to --out, or to a results folder next to the program (experiments/VectorSearch.Experiments/bin/Release/net10.0/results) when --out is not given.";

    /// <summary>The value after <paramref name="name"/>, or null.</summary>
    public string? Arg(string name)
    {
        int i = Array.IndexOf(args, name);
        return i >= 0 && i + 1 < args.Length ? args[i + 1] : null;
    }

    /// <summary>The settings a child process must share with its driver (not --part or its own options).</summary>
    public List<string> ChildArgs()
    {
        var common = new List<string> { Folder, "--out", OutDir };
        if (DataName != Dataset.Sift) common.AddRange(["--data", DataName]);
        if (Quick) common.Add("--quick");
        if (Hnsw) common.AddRange(["--index", "hnsw"]);
        if (BaseLimit != int.MaxValue) common.AddRange(["--n", BaseLimit.ToString()]);
        return common;
    }

    internal static (int M, int EfC)[] ParseConfigs(string text) =>
        text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Select(pair => pair.Split(':'))
            .Select(p => p.Length == 2 ? (int.Parse(p[0]), int.Parse(p[1])) : throw new FormatException($"Expected M:efConstruction, got \"{string.Join(':', p)}\"."))
            .ToArray();
}
