using XOR;

namespace XORTests;

public class LayerTests
{
    [Fact]
    public void FeedForward_ReturnsExpected_ForSimpleLayer()
    {
        // Arrange: two neurons
        var neuron1 = new Neuron([1, 2], 0); // weighted sum: 1*1 + 2*1 = 3
        var neuron2 = new Neuron([-1, 0.5], 1); // weighted sum: -1*1 + 0.5*1 + 1 = 0.5
        var layer = new Layer([neuron1, neuron2]);
        double[] inputs = [1, 1];
        // Act
        var result = layer.FeedForward(inputs);
        // Assert
        Assert.Equal(3.0.Sigmoid(), result[0], 5);
        Assert.Equal(0.5.Sigmoid(), result[1], 5);
    }

    [Fact]
    public void FeedForward_ReturnsHalf_ForZeroWeightsAndBiases()
    {
        var neuron1 = new Neuron([0, 0], 0);
        var neuron2 = new Neuron([0, 0], 0);
        var layer = new Layer([neuron1, neuron2]);
        double[] inputs = [5, -3];
        var result = layer.FeedForward(inputs);
        Assert.All(result, r => Assert.Equal(0.5, r, 5));
    }

    [Fact]
    public void FeedForward_ReturnsEmpty_ForNoNeurons()
    {
        var layer = new Layer([]);
        double[] inputs = [1, 2];
        var result = layer.FeedForward(inputs);
        Assert.Empty(result);
    }
}