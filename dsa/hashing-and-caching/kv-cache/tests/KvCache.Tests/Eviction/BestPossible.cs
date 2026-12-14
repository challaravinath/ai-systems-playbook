using KvCache.Eviction;

namespace KvCache.Tests.Eviction;

/// <summary>
/// The answer key for eviction: the most hit blocks any eviction choices can get on a small workload. Requests
/// are admitted in order with up to `window` in flight: request i is released just before request i + window is
/// admitted, and the rest at the end (see Replay). Every time the cache must evict, each kept block is
/// tried in turn; the workload is replayed from the start for every combination of choices (a search over all
/// branches, so only for small cases). Any policy makes one of these combinations of choices, so none can beat it.
/// </summary>
internal static class BestPossible
{
    /// <summary>The best hit count over every combination of eviction choices, and how many combinations there were.</summary>
    public static (long Hits, int Runs) Search(int capacity, int blockSize, IReadOnlyList<Replay.Request> workload, int window = 1, int maxRuns = 200_000)
    {
        var choices = new List<int>();
        long best = -1;
        int runs = 0;

        while (true)
        {
            var policy = new Chooser(choices);
            best = Math.Max(best, Replay.Hits(capacity, blockSize, workload, policy, window));
            if (++runs > maxRuns)
                throw new InvalidOperationException($"More than {maxRuns} runs; make the workload smaller.");

            // Next combination, like an odometer: bump the last choice that has another option, drop the rest.
            var options = policy.Options;
            int last = options.Count - 1;
            while (last >= 0 && choices[last] + 1 >= options[last])
                last--;
            if (last < 0)
                return (best, runs);
            choices.RemoveRange(last + 1, choices.Count - last - 1);
            choices[last]++;
        }
    }

    /// <summary>
    /// Evicts the kept block named by the next choice (kept blocks in block id order). Past the given choices it
    /// takes the first and records that choice, so every run walks one full path.
    /// </summary>
    private sealed class Chooser(List<int> choices) : IEvictionPolicy
    {
        private readonly SortedDictionary<int, ulong> _kept = [];
        private int _decision;

        /// <summary>How many kept blocks there were to choose from at each eviction of this run.</summary>
        public List<int> Options { get; } = [];

        public int Count => _kept.Count;

        public void OnAccess(ulong key, bool hit)
        {
        }

        public void OnKept(int block, ulong key) => _kept.Add(block, key);

        public void OnReused(int block) => _kept.Remove(block);

        public bool TryEvict(out int block, out ulong key)
        {
            if (_kept.Count == 0)
            {
                (block, key) = (-1, 0);
                return false;
            }

            if (_decision == choices.Count)
                choices.Add(0);
            Options.Add(_kept.Count);
            (block, key) = _kept.ElementAt(choices[_decision++]);
            _kept.Remove(block);
            return true;
        }
    }
}
