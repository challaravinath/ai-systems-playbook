using System.Text.Json;

namespace KvCache.Traces;

/// <summary>
/// Reads a Mooncake FAST'25 trace (kvcache-ai/Mooncake, FAST25-release/traces): one JSON object per line with
/// timestamp, input_length, output_length and hash_ids. The trace README: "Remapped prefix block hashes. The
/// block size is 512 tokens. Identical hash IDs indicate reusable prefix KV cache blocks."
/// <para>
/// There is one id per 512 tokens of input, rounded up, so the last id usually names a partly filled block.
/// Only full blocks are cached here, as in vLLM ("We only cache full blocks"), so only the first
/// input_length / 512 ids become keys; the rest of the prompt and the output are private tokens.
/// A scan of both files found every id at one position only, always after the same parent id, so an equal id
/// means an equal chain of ids before it. They are used as keys as they are.
/// </para>
/// Private tokens are counted in 512-token blocks, so the block manager must use the same block size.
/// Any line that breaks this shape throws, naming its line number, so a change in the format can't pass quietly.
/// Fields other than the four are ignored.
/// </summary>
public static class MooncakeTrace
{
    public const int BlockSize = 512;

    /// <summary>Reads lazily. A missing path or file throws here, at the call, not on the first read.</summary>
    public static IEnumerable<TraceRequest> Read(string path)
    {
        ArgumentNullException.ThrowIfNull(path);
        if (!File.Exists(path))
            throw new FileNotFoundException("Trace file not found.", path);
        return ReadFile(path);
    }

    /// <summary>Reads lazily. A null reader throws here, at the call.</summary>
    public static IEnumerable<TraceRequest> Read(TextReader reader)
    {
        ArgumentNullException.ThrowIfNull(reader);
        return ReadLines(reader);
    }

    private static IEnumerable<TraceRequest> ReadFile(string path)
    {
        using var reader = new StreamReader(path);
        foreach (var request in ReadLines(reader))
            yield return request;
    }

    private static IEnumerable<TraceRequest> ReadLines(TextReader reader)
    {
        int lineNumber = 0;
        while (reader.ReadLine() is { } line)
        {
            lineNumber++;
            if (string.IsNullOrWhiteSpace(line))
                continue;
            yield return Parse(line, lineNumber);
        }
    }

    private static TraceRequest Parse(string line, int lineNumber)
    {
        try
        {
            using var json = JsonDocument.Parse(line);
            var root = json.RootElement;
            long timestamp = root.GetProperty("timestamp").GetInt64();
            int input = root.GetProperty("input_length").GetInt32();
            int output = root.GetProperty("output_length").GetInt32();
            var hashIds = root.GetProperty("hash_ids");

            if (input < 0 || output < 0)
                throw new FormatException("lengths can't be negative");
            int expected = input / BlockSize + (input % BlockSize == 0 ? 0 : 1);
            if (hashIds.GetArrayLength() != expected)
                throw new FormatException($"{hashIds.GetArrayLength()} hash ids for {input} input tokens; expected one per {BlockSize}, rounded up");
            var ids = hashIds.EnumerateArray().Select(id => id.GetInt64()).ToArray();
            if (ids.Any(id => id < 0))
                throw new FormatException("hash ids can't be negative");

            int full = input / BlockSize;
            var keys = ids.Take(full).Select(id => (ulong)id).ToArray();
            return new TraceRequest(timestamp, keys, checked(input - full * BlockSize + output), input, output);
        }
        catch (Exception e) when (e is JsonException or KeyNotFoundException or InvalidOperationException or FormatException or OverflowException)
        {
            throw new FormatException($"Trace line {lineNumber} is not a Mooncake request: {e.Message}", e);
        }
    }
}
