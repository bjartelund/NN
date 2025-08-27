namespace XOR;

public static class Helpers
{

    public static double Sigmoid(this double z)
    {
        return 1.0 / (1.0 + Math.Exp(-z));
    }
    
}