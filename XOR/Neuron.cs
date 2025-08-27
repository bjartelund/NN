namespace XOR;

public record Neuron(double[] Weights, double Bias)
{
    public double FeedForward(double[] inputs) => (inputs.Zip(Weights).Sum(t => t.First * t.Second) + Bias).Sigmoid();
}