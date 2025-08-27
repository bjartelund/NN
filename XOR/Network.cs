namespace XOR;

public record Network(Layer Hidden, Layer Output)
{
    public double FeedForward(double[] inputs)
    {
    var hiddenOutputs = Hidden.FeedForward(inputs);

        return Output.FeedForward(hiddenOutputs)[0];}
    }