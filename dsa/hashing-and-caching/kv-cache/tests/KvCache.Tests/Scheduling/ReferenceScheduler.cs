using KvCache.Scheduling;
using KvCache.Tests.Blocks;

namespace KvCache.Tests.Scheduling;

/// <summary>
/// The answer key for Scheduler. It has the same rules, written as plainly as possible on the plain
/// ReferenceCache, with lists, linear scans and no code shared with Scheduler except the cost formula. Slow, but
/// each rule is one obvious line. Its chunked prefill lines follow the scheduler's closely, so a mistake in that
/// rule would be shared. The hand-worked chunking tests in SchedulerTests are what check it. It runs on the GPU
/// cache alone, so nothing is ever loaded or copied here.
/// </summary>
internal sealed class ReferenceScheduler(int capacity, int blockSize, CostModel cost, int budget, int maxRunning, bool chunked)
{
    internal sealed class Job
    {
        public required long Id;
        public required long Arrival;
        public required List<ulong> Keys;
        public required int Prompt;
        public required int Output;
        public int Computed;
        public int Generated;
        public int Blocks;
        public double? First;
        public double? Finish;
    }

    internal readonly record struct Step(double Start, double End, int Batched, long Context, int Copies, int Running, int Waiting, int Waited);

    private readonly ReferenceCache _cache = new(capacity, blockSize);

    public List<Step> Steps { get; } = [];

    private int BlocksFor(int tokens) => tokens / blockSize + (tokens % blockSize == 0 ? 0 : 1);

    public List<Job> Run(List<Job> jobs)
    {
        var notArrived = new List<Job>(jobs);
        var waiting = new List<Job>();
        var running = new List<Job>();
        double clock = 0;

        while (notArrived.Count + waiting.Count + running.Count > 0)
        {
            foreach (var j in notArrived.Where(j => j.Arrival <= clock).ToList())
            {
                waiting.Add(j);
                notArrived.Remove(j);
            }
            if (running.Count == 0 && waiting.Count == 0)
            {
                clock = notArrived[0].Arrival;
                continue;
            }

            int left = budget;
            long context = 0;
            int waited = 0;
            var work = new List<(Job Job, int Tokens)>();

            // Running requests first. Each computes what it hasn't yet, growing its blocks if needed. With chunking
            // it computes as much as the budget left allows, and once the budget is gone the rest wait.
            foreach (var j in running)
            {
                int tokens = j.Prompt + j.Generated - j.Computed;
                if (chunked)
                {
                    if (left == 0)
                        break;
                    tokens = Math.Min(tokens, left);
                }
                else if (tokens > left)
                {
                    continue;
                }
                int more = BlocksFor(j.Computed + tokens) - j.Blocks;
                if (more > 0 && !_cache.TryGrow(j.Id, more))
                {
                    waited++;
                    continue;
                }
                j.Blocks += more;
                left -= tokens;
                context += j.Computed;
                work.Add((j, tokens));
            }

            // Then waiting requests in order, stopping at the first that can't start. None if anyone waited.
            while (waited == 0 && waiting.Count > 0 && running.Count < maxRunning)
            {
                var j = waiting[0];
                var keys = j.Keys;
                int hits = keys.TakeWhile(_cache.Contains).Count();
                if (hits * blockSize >= j.Prompt)
                {
                    keys = keys.Take((j.Prompt - 1) / blockSize).ToList();
                    hits = keys.TakeWhile(_cache.Contains).Count();
                }
                int tokens = j.Prompt - hits * blockSize;
                if (chunked)
                    tokens = Math.Min(tokens, left);
                if (tokens == 0 || tokens > left)
                    break;
                int blocks = BlocksFor(hits * blockSize + tokens);
                if (_cache.TryStart(j.Id, keys, blocks - hits) is null)
                    break;
                waiting.RemoveAt(0);
                running.Add(j);
                j.Blocks = blocks;
                j.Computed = hits * blockSize;
                left -= tokens;
                context += j.Computed;
                work.Add((j, tokens));
            }

            int batched = budget - left;
            if (batched == 0)
            {
                if (notArrived.Count == 0)
                    throw new InvalidOperationException("stuck");
                clock = Math.Max(clock, notArrived[0].Arrival);
                continue;
            }

            double start = clock;
            clock += cost.StepMs(batched, context, 0, blockSize);
            Steps.Add(new Step(start, clock, batched, context, 0, running.Count, waiting.Count, waited));

            foreach (var (j, tokens) in work)
            {
                j.Computed += tokens;
                if (j.Computed < j.Prompt + j.Generated)
                    continue;
                j.Generated++;
                j.First ??= clock;
                if (j.Generated < j.Output)
                    continue;
                j.Finish = clock;
                _cache.Release(j.Id);
                running.Remove(j);
            }
        }
        return jobs;
    }
}
