using KvCache.Traces;

namespace KvCache.Tests.Traces;

public class MooncakeTraceTests
{
    private static List<TraceRequest> Read(string text) => MooncakeTrace.Read(new StringReader(text)).ToList();

    [Fact]
    public void Only_full_blocks_get_keys_and_the_rest_is_private()
    {
        // 1,100 input tokens: two full blocks of 512 and 76 tokens in a partly filled third block (id 2).
        var requests = Read("""{"timestamp": 5, "input_length": 1100, "output_length": 7, "hash_ids": [0, 1, 2]}""");

        var r = Assert.Single(requests);
        Assert.Equal(5, r.TimestampMs);
        Assert.Equal([0UL, 1UL], r.FullBlockKeys);
        Assert.Equal(76 + 7, r.PrivateTokens);
        Assert.Equal(1100, r.InputTokens);
        Assert.Equal(7, r.OutputTokens);
    }

    [Fact]
    public void The_output_is_kept_apart_from_the_partly_filled_prompt_block()
    {
        // Private tokens mix the prompt's last 100 tokens with no output tokens. A scheduler needs them apart.
        var r = Assert.Single(Read("""{"timestamp": 0, "input_length": 612, "output_length": 0, "hash_ids": [1, 2]}"""));

        Assert.Equal(100, r.PrivateTokens);
        Assert.Equal(0, r.OutputTokens);
        Assert.Equal(r.PrivateTokens - r.OutputTokens, r.InputTokens - r.FullBlockKeys.Count * MooncakeTrace.BlockSize);
    }

    [Fact]
    public void An_exact_multiple_of_the_block_size_has_no_partial_block()
    {
        var r = Assert.Single(Read("""{"timestamp": 0, "input_length": 1024, "output_length": 3, "hash_ids": [4, 9]}"""));

        Assert.Equal([4UL, 9UL], r.FullBlockKeys);
        Assert.Equal(3, r.PrivateTokens);
        Assert.Equal(3, r.OutputTokens);
    }

    [Fact]
    public void A_prompt_shorter_than_one_block_has_no_keys()
    {
        var r = Assert.Single(Read("""{"timestamp": 0, "input_length": 100, "output_length": 20, "hash_ids": [7]}"""));

        Assert.Empty(r.FullBlockKeys);
        Assert.Equal(120, r.PrivateTokens);
        Assert.Equal(20, r.OutputTokens);
    }

    [Fact]
    public void Lines_are_read_in_order_and_blank_lines_are_skipped()
    {
        var requests = Read(
            """
            {"timestamp": 0, "input_length": 512, "output_length": 1, "hash_ids": [0]}

            {"timestamp": 30, "input_length": 1536, "output_length": 2, "hash_ids": [0, 1, 2]}

            """);

        Assert.Equal([0L, 30L], requests.Select(r => r.TimestampMs));
        Assert.Equal([1, 3], requests.Select(r => r.FullBlockKeys.Count));
    }

    [Fact]
    public void An_empty_prompt_has_no_keys_and_only_output_tokens()
    {
        var r = Assert.Single(Read("""{"timestamp": 0, "input_length": 0, "output_length": 9, "hash_ids": []}"""));

        Assert.Empty(r.FullBlockKeys);
        Assert.Equal(9, r.PrivateTokens);
        Assert.Equal(9, r.OutputTokens);
    }

    [Fact]
    public void Extra_fields_are_ignored()
    {
        var r = Assert.Single(Read("""{"timestamp": 0, "input_length": 512, "output_length": 1, "hash_ids": [3], "model": "x"}"""));

        Assert.Equal([3UL], r.FullBlockKeys);
    }

    [Fact]
    public void A_file_is_read_line_by_line_from_its_path()
    {
        string path = Path.GetTempFileName();
        try
        {
            File.WriteAllText(path, "{\"timestamp\": 7, \"input_length\": 600, \"output_length\": 2, \"hash_ids\": [1, 2]}\n");

            var r = Assert.Single(MooncakeTrace.Read(path));

            Assert.Equal((7L, 1, 88 + 2, 2), (r.TimestampMs, r.FullBlockKeys.Count, r.PrivateTokens, r.OutputTokens));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void Blank_lines_count_toward_the_line_number()
    {
        var error = Assert.Throws<FormatException>(() => Read("\n\n{\"timestamp\": 0}"));

        Assert.Contains("line 3", error.Message);
    }

    [Theory]
    [InlineData("""{"timestamp": 0, "input_length": 1100, "output_length": 1, "hash_ids": [0, 1]}""")]
    [InlineData("""{"timestamp": 0, "input_length": 1024, "output_length": 1, "hash_ids": [0, 1, 2]}""")]
    [InlineData("""{"timestamp": 0, "input_length": -1, "output_length": 1, "hash_ids": []}""")]
    [InlineData("""{"timestamp": 0, "input_length": 10, "output_length": -1, "hash_ids": [0]}""")]
    [InlineData("""{"timestamp": 0, "input_length": 10, "output_length": 1, "hash_ids": [-3]}""")]
    [InlineData("""{"timestamp": 0, "input_length": 10, "output_length": 1}""")]
    [InlineData("""{"timestamp": 0.5, "input_length": 10, "output_length": 1, "hash_ids": [0]}""")]
    [InlineData("""{"timestamp": 0, "input_length": 10, "output_length": 1, "hash_ids": [9223372036854775808]}""")]
    [InlineData("""{"timestamp": 0,""")]
    [InlineData("""[1]""")]
    [InlineData("""null""")]
    [InlineData("""{"timestamp": 0, "input_length": 10, "output_length": 1, "hash_ids": "x"}""")]
    [InlineData("""{"timestamp": 0, "input_length": 1000, "output_length": 2147483600, "hash_ids": [0, 1]}""")]
    public void A_line_that_breaks_the_format_throws_with_its_line_number(string line)
    {
        var error = Assert.Throws<FormatException>(() => Read("{\"timestamp\": 0, \"input_length\": 512, \"output_length\": 1, \"hash_ids\": [0]}\n" + line));

        Assert.Contains("line 2", error.Message);
    }

    [Fact]
    public void Bad_arguments_throw_at_the_call_not_on_the_first_read()
    {
        Assert.Throws<ArgumentNullException>(() => MooncakeTrace.Read((TextReader)null!));
        Assert.Throws<ArgumentNullException>(() => MooncakeTrace.Read((string)null!));
        Assert.Throws<FileNotFoundException>(() => MooncakeTrace.Read(Path.Combine(Path.GetTempPath(), Guid.NewGuid() + ".jsonl")));
    }
}
