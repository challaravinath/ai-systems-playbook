using VectorSearch.Experiments;

namespace VectorSearch.Tests;

public class AnswerKeyTests
{
    [Fact]
    public void The_seven_point_answer_key_is_the_exact_ranking()
    {
        var points = new VectorSet([1, 1, 2, 1, 1, 2, 4, 4, 8, 8, 9, 8, 8, 9], 2);
        var queries = new VectorSet([5.5f, 5.5f, 0, 0], 2);
        var key = AnswerKey.Compute(points, queries, 3);
        Assert.Equal(3, key.Width);
        Assert.Equal([3, 4, 5], key[0].ToArray());      // G 4.5, D 12.5, E 18.5 (F ties E, loses on id)
        Assert.Equal([0, 1, 2], key[1].ToArray());      // A 2, B 5, C 5 (B before C on id)
    }

    [Fact]
    public void k_out_of_range_throws()
    {
        var points = new VectorSet([1, 1, 2, 2], 2);
        Assert.Throws<ArgumentOutOfRangeException>(() => AnswerKey.Compute(points, points, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => AnswerKey.Compute(points, points, 3));
    }
}
