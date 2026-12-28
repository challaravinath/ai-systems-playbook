using System.Diagnostics;
using System.Runtime.InteropServices;
using KvCache.Sweep;
using KvCache.Traces;

/// <summary>
/// Part B's sweep on the Mooncake traces: every case of <see cref="SchedulerGrid"/>, up to 4 runs side by side.
///
///   dotnet run -c Release --project experiments/KvCache.Experiments --
///     --scheduler [--swap-space] &lt;data folder&gt; [--out dir] [--quick]
///
/// The results are written once, when every run is done, so a file never mixes two builds. --quick runs the published
/// speeds on the whole GPU only (54 runs), for a short check. --swap-space runs <see cref="SchedulerGrid.SwapCases"/>
/// instead (72 runs, 24 with --quick), swap with 4, 16 and 64 GiB next to recompute, into files of its own. Latencies are simulated time on one simulated A100
/// replaying each trace slower than recorded; the trace came from a cluster. The CSV is the same on every run.
/// Exit code: 0 when every run keeps the rules, 1 when one breaks a rule or fails (the sweep stops, says why in a
/// -failed.md file and leaves earlier results alone), 2 on bad arguments or missing trace files.
/// </summary>
internal static class SchedulerExperiment
{
    public static int Run(string dataDir, string outDir, bool quick, bool swapSpace)
    {
        var traces = new Dictionary<string, IReadOnlyList<TraceRequest>>();
        foreach (var (name, file) in new[] { ("conversation", "conversation_trace.jsonl"), ("toolagent", "toolagent_trace.jsonl") })
        {
            string path = Path.Combine(dataDir, file);
            if (!File.Exists(path))
            {
                Console.Error.WriteLine($"Trace file not found: {Path.GetFullPath(path)}");
                return 2;
            }
            traces[name] = MooncakeTrace.Read(path).ToList();
        }

        var cases = (swapSpace ? SchedulerGrid.SwapCases([.. traces.Keys]) : SchedulerGrid.Cases([.. traces.Keys]))
            .Where(c => !quick || (c.Speeds == Speeds.Normal && c.GpuShare == 1))
            .ToList();

        // Each trace and speeds has its own base speed, so each such group is a sweep of its own. Groups share only the
        // traces, which nothing writes to, and every time is simulated, so running them side by side changes no number.
        var groups = cases.GroupBy(c => (c.Trace, c.Speeds)).Select(g => g.ToList()).ToList();
        int parallel = Math.Min(groups.Count, Math.Clamp(Environment.ProcessorCount / 2, 1, 4));
        Console.Error.WriteLine($"{cases.Count} runs, up to {parallel} side by side.");
        var clock = Stopwatch.StartNew();
        var gate = new object();
        var rows = new Dictionary<SchedulerCase, SchedulerRow>();
        string? failure = null;
        Parallel.ForEach(groups, new ParallelOptions { MaxDegreeOfParallelism = parallel }, (group, loop) =>
        {
            SchedulerRow? last = null;
            try
            {
                SchedulerSweep.Run(traces, group, row =>
                {
                    lock (gate)
                    {
                        // Another group failed: stop here too.
                        if (failure is not null)
                            throw new OperationCanceledException();
                        last = row;
                        rows.Add(row.Case, row);
                        Console.Error.WriteLine($"[{clock.Elapsed:hh\\:mm\\:ss}] {rows.Count}/{cases.Count}: {row.Case}");
                    }
                });
            }
            catch (OperationCanceledException)
            {
            }
            catch (Exception e)
            {
                // A broken rule, or an error in the code: either way there are no results. The sweep checks each row
                // right after handing it out, so the last row is the evidence if a rule broke.
                lock (gate)
                    failure ??= $"{e}\n\nThe last row before it:\n\n{(last is null ? "none" : SchedulerReport.Csv([last]))}";
                loop.Stop();
            }
        });

        Directory.CreateDirectory(outDir);
        string stem = Path.Combine(outDir, (swapSpace ? "scheduler-swap-space" : "scheduler-results") + (quick ? "-quick" : ""));
        if (failure is not null)
        {
            File.WriteAllText(stem + "-failed.md", failure + "\n");
            Console.WriteLine($"FAIL {failure}");
            return 1;
        }

        var facts = new List<string>
        {
            $"# KV cache Part B {(swapSpace ? "swap space check" : "sweep")}{(quick ? " (quick)" : "")}",
            "",
            $"Run {DateTimeOffset.Now:yyyy-MM-dd HH:mm zzz}. {RuntimeInformation.OSDescription}, {RuntimeInformation.FrameworkDescription}.",
            $"{rows.Count} runs in {clock.Elapsed:hh\\:mm\\:ss}, up to {parallel} side by side.",
            "",
            $"Llama-3-8B on one simulated A100 80GB: {SchedulerGrid.GpuBlocks(1)} blocks of {SchedulerGrid.BlockSize} tokens estimated to fit beside the weights.",
            $"vLLM's A100 API-server defaults: budget {SchedulerGrid.TokenBudget} tokens a step, at most {SchedulerGrid.MaxRunning} running, chunked prefill on;",
            swapSpace
                ? $"swap runs use {string.Join(", ", SchedulerGrid.SwapSizesGiB)} GiB of swap space (V0's default is {SchedulerGrid.SwapSpaceGiB}); the swap_blocks column has it in blocks."
                : $"swap runs use V0's default swap space, {SchedulerGrid.SwapSpaceGiB} GiB = {SchedulerGrid.SwapBlocks} blocks.",
            "Each trace is replayed slower than recorded (one GPU can't serve a cluster's trace): times are simulated, on one",
            "simulated GPU, and are never comparable with the system the trace was recorded on.",
            "",
        };
        foreach (var (name, trace) in traces)
        {
            var control = SchedulerChecks.Control(trace);
            facts.Add($"- {name}: {trace.Count} requests. Control with room for every block: {control.Hits} hits against Part A's bound of "
                + $"{control.Bound}, {control.Evictions} evictions.");
        }
        facts.Add("");
        facts.Add("Every run kept the rules.");
        File.WriteAllText(stem + ".csv", SchedulerReport.Csv([.. cases.Select(c => rows[c])]));
        File.WriteAllText(stem + ".md", string.Join('\n', facts) + "\n");
        Console.WriteLine($"Done: {rows.Count} runs written to {Path.GetFullPath(stem)}.csv.");
        return 0;
    }
}
