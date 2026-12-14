using BenchmarkDotNet.Running;
using VectorSearch.Benchmarks;

// Needs the SIFT1M files (never in the repo; see the README for the download):
//   SIFT_DIR=<folder with sift_base.fvecs, sift_learn.fvecs, sift_query.fvecs> dotnet run -c Release -- --filter '*'
// (bash; quote the * so the shell does not expand it to file names)
BenchmarkSwitcher.FromAssembly(typeof(SearchBenchmarks).Assembly).Run(args);
