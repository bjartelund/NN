using XOR;

namespace XORTests;

public class NeuronTests
{
    [Fact]
    public void FeedForward_ReturnsExpected_ForSimpleInput()
    {
        // Arrange: weights = [1, 2], bias = 0, inputs = [1, 1]
        var neuron = new Neuron([1, 2], 0);
        double[] inputs = [1, 1];
        // Weighted sum = 1*1 + 1*2 + 0 = 3
        // Sigmoid(3) ≈ 0.952574
        var expected = Helpers.Sigmoid(3);
        // Act
        var result = neuron.FeedForward(inputs);
        // Assert
        Assert.Equal(expected, result, 5);
    }

    [Fact]
    public void FeedForward_ReturnsExpected_ForZeroWeightsAndBias()
    {
        var neuron = new Neuron([0, 0], 0);
        double[] inputs = [5, -3];
        // Weighted sum = 0*5 + 0*(-3) + 0 = 0
        // Sigmoid(0) = 0.5
        const double expected = 0.5;
        var result = neuron.FeedForward(inputs);
        Assert.Equal(expected, result, 5);
    }
}