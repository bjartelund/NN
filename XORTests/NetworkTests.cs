using XOR;

namespace XORTests;

public class NetworkTests
{



    private static Network BuildXorNetwork()
    {
        var hidden = new Layer([new Neuron([20, 20], -10), new Neuron([20, 20], -30)]);

        var output = new Layer([new Neuron([20, -20], -10)]);

        return new Network(hidden, output);
    }

    [Theory]
    [InlineData(0.0, 0.0, 0)]
    [InlineData(0.0, 1.0, 1)]
    [InlineData(1.0, 0.0, 1)]
    [InlineData(1.0, 1.0, 0)]
    public void Xor_forward_classifies_correctly(double x0, double x1, int expectedClass)
    {
        var net = BuildXorNetwork();

        var yhat = net.FeedForward([x0, x1]);
        var cls = yhat > 0.5 ? 1 : 0;

        Assert.Equal(expectedClass, cls);

    }
}