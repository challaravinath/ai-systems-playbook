using VectorSearch.Experiments;

namespace VectorSearch.Tests;

public class ExperimentSettingsTests
{
    [Fact]
    public void Defaults_are_the_IVF_driver_on_all_data()
    {
        var s = ExperimentSettings.Parse(["data"])!;
        Assert.Equal(("data", "driver", false, false, int.MaxValue), (s.Folder, s.Mode, s.Hnsw, s.Quick, s.BaseLimit));
        Assert.Equal([256, 512, 1024, 2048], s.Nlists);
        Assert.Equal(1000, s.TimedQueries);
        Assert.Equal(ExperimentSettings.DefaultHnswConfigs, s.HnswConfigs);
    }

    [Fact]
    public void Hnsw_options_are_read_and_passed_to_children()
    {
        var s = ExperimentSettings.Parse(["data", "--index", "hnsw", "--n", "100000", "--quick", "--configs", "16:100, 32:200", "--out", "o"])!;
        Assert.Equal("hnsw-driver", s.Mode);
        Assert.Equal([(16, 100), (32, 200)], s.HnswConfigs);
        Assert.Equal(200, s.TimedQueries);
        Assert.Equal(["data", "--out", "o", "--quick", "--index", "hnsw", "--n", "100000"], s.ChildArgs());
    }

    [Fact]
    public void A_dataset_name_reaches_children_and_result_file_names()
    {
        var sift = ExperimentSettings.Parse(["data"])!;
        Assert.Equal(("sift", ""), (sift.DataName, sift.ResultsSuffix));
        var clustered = ExperimentSettings.Parse(["data", "--data", "clustered", "--out", "o"])!;
        Assert.Equal("-clustered", clustered.ResultsSuffix);
        Assert.Equal(["data", "--out", "o", "--data", "clustered"], clustered.ChildArgs());
        Assert.Throws<ArgumentException>(() => ExperimentSettings.Parse(["data", "--data", "../x"]));
    }

    [Fact]
    public void A_part_overrides_the_driver()
    {
        Assert.Equal("hnsw", ExperimentSettings.Parse(["data", "--index", "hnsw", "--part", "hnsw"])!.Mode);
        Assert.Equal("time-exact", ExperimentSettings.Parse(["data", "--part", "time-exact"])!.Mode);
    }

    [Fact]
    public void Bad_command_lines_are_refused()
    {
        Assert.Null(ExperimentSettings.Parse([]));
        Assert.Null(ExperimentSettings.Parse(["--quick"]));
        Assert.Throws<FormatException>(() => ExperimentSettings.ParseConfigs("16-100"));
    }
}
