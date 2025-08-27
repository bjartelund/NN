using XOR;

namespace XORTests;

public class SigmoidTests
{
    [Fact]
    public void Sigmoid_ReturnsHalf_ForZeroInput()
    {
        var result = Helpers.Sigmoid(0);
        Assert.Equal(0.5, result, 5);
    }

    [Fact]
    public void Sigmoid_ReturnsNearOne_ForLargePositiveInput()
    {
        var result = Helpers.Sigmoid(100);
        Assert.True(result > 0.9999);
    }

    [Fact]
    public void Sigmoid_ReturnsNearZero_ForLargeNegativeInput()
    {
        var result = Helpers.Sigmoid(-100);
        Assert.True(result < 0.0001);
    }
}