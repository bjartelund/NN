namespace XOR;

public record Layer(List<Neuron> Neurons)
{
    public double[] FeedForward(double[] inputs) => Neurons.Select(n => n.FeedForward(inputs)).ToArray();
};