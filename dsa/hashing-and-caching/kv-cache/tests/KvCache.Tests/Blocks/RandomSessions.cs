namespace KvCache.Tests.Blocks;

/// <summary>
/// A random workload shared by the block-manager and policy tests: 5 sessions that resend a growing prefix,
/// sometimes start over, sometimes change a key or repeat one, with up to 3 requests in flight. A request joins
/// the in-flight set only when the test calls Admitted.
/// </summary>
internal static class RandomSessions
{
    internal sealed class Step
    {
        private readonly List<long> _live;
        internal Step(List<long> live) => _live = live;
        public long? Release { get; init; }
        public long Request { get; init; }
        public List<ulong> Keys { get; init; } = [];
        public int PrivateTokens { get; init; }
        public void Admitted() => _live.Add(Request);
    }

    public static IEnumerable<Step> Steps(int seed, int count)
    {
        var rng = new Random(seed);
        var sessions = Enumerable.Range(0, 5).Select(s => new List<ulong> { (ulong)(1000 * (s + 1)) }).ToList();
        var live = new List<long>();
        long next = 0;

        for (int i = 0; i < count; i++)
        {
            if (live.Count > 0 && (live.Count >= 3 || rng.Next(2) == 0))
            {
                long done = live[rng.Next(live.Count)];
                live.Remove(done);
                yield return new Step(live) { Release = done };
                continue;
            }

            var session = sessions[rng.Next(sessions.Count)];
            if (rng.Next(4) == 0)
                session.Add(session[^1] + 1);
            if (rng.Next(10) == 0)
                session.RemoveRange(1, session.Count - 1);
            var keys = session.ToList();
            if (rng.Next(5) == 0)
                keys[rng.Next(keys.Count)] += 500;
            if (rng.Next(20) == 0)
                keys.Insert(rng.Next(keys.Count + 1), keys[rng.Next(keys.Count)]);

            yield return new Step(live) { Request = next++, Keys = keys, PrivateTokens = rng.Next(0, 9) };
        }
    }
}
