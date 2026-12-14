using VectorSearch.Experiments;

namespace VectorSearch.Tests;

/// <summary>Where the TEXMEX reader puts each row, checked without writing a large file.</summary>
public class TexmexTests
{
    [Fact]
    public void Row_offsets_are_right_past_2_GB_of_values()
    {
        // Row 4,194,304 of d = 128 starts at value 536,870,912, which is byte 2,147,483,648: one past int.MaxValue.
        // A SIFT10M slice of 5,000,000 rows reaches it; SIFT1M (1,000,000 rows) does not. Texmex.Read places
        // every row with ValueIndex; a file that big is too large for a test, so the helper is tested here.
        Assert.Equal(536_870_912, Texmex.ValueIndex(4_194_304, 128));
        Assert.Equal(4_999_999 * 128, Texmex.ValueIndex(4_999_999, 128));
        Assert.Equal(0, Texmex.ValueIndex(0, 128));
        Assert.Equal(15, Texmex.ValueIndex(5, 3));
    }

    [Fact]
    public void A_row_index_past_one_array_is_refused()
    {
        Assert.Throws<OverflowException>(() => Texmex.ValueIndex(int.MaxValue, 2));
    }
}
