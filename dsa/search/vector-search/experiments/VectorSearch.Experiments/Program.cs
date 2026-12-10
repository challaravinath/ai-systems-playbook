using System.Globalization;
using VectorSearch.Experiments;

// Experiments on SIFT1M and generated data. One entry point; each experiment lives in its own class.
//
//   IVF (Part A):  dotnet run -c Release --project experiments/VectorSearch.Experiments -- <sift folder> [--out dir] [--machine "cpu name"] [--quick]
//   HNSW (Part B): add --index hnsw [--configs "16:100,32:200"] [--n N]
//   Clustered data: <data folder> --part generate [--spread 1.5] writes the generated dataset (see ClusteredData)
//
//   IVF vs HNSW:   --part compare --sweeps <folder with both sweeps' csv files> (see HeadToHead)
//   Difficulty:    --part difficulty  relative contrast and local intrinsic dimension from exact distances (see DataDifficulty)
//   Scan order:    --part scan-order [--nlist 2048] why a full IVF scan costs more than exact (see ScanOrderCheck)
//
// A driver starts every timed part in a fresh process of this program (see ChildRunner) and writes the report.

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;

var s = ExperimentSettings.Parse(args);
if (s is null) { Console.Error.WriteLine(ExperimentSettings.Usage); return 2; }
Directory.CreateDirectory(s.PartsDir);

return s.Mode switch
{
    "driver" => IvfExperiment.RunDriver(s),
    "recall" => IvfExperiment.RunRecall(s),
    "time" => IvfExperiment.RunTime(s, int.Parse(s.Arg("--nlist")!)),
    "time-exact" => ExactBaseline.Run(s),
    "difficulty" => DataDifficulty.Run(s),
    "scan-order" => ScanOrderCheck.Run(s, int.Parse(s.Arg("--nlist") ?? "2048")),
    "hnsw-driver" => HnswExperiment.RunDriver(s),
    "generate" => ClusteredData.Generate(s),
    "compare" => HeadToHead.RunDriver(s),
    "compare-target" => HeadToHead.RunTarget(s, double.Parse(s.Arg("--target")!)),
    "hnsw" => HnswExperiment.RunPart(s, int.Parse(s.Arg("--m")!), int.Parse(s.Arg("--efc")!)),
    _ => throw new ArgumentException($"Unknown --part \"{s.Mode}\". {ExperimentSettings.Usage}"),
};
