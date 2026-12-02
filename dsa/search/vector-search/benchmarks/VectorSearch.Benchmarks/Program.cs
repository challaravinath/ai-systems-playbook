using BenchmarkDotNet.Running;
using VectorSearch.Benchmarks;

// Needs the SIFT1M files (never in the repo; see the README for the download):
//   set SIFT_DIR=<folder with sift_base.fvecs, sift_learn.fvecs, sift_query.fvecs>
//   dotnet run -c Release -- --filter *
BenchmarkSwitcher.FromAssembly(typeof(SearchBenchmarks).Assembly).Run(args);
