
using XOR;

double[][] inputs =
[
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
];

double[] outputs = [0, 1, 1, 0];

// no backpropagation, just hardcoded weights and biases
double[,] W1 = { {20, 20}, {20, 20} }; // [ [x0->h1, x0->h2], [x1->h1, x1->h2] ]
double[]   b1 = [-10, -30];          // [b_h1, b_h2]
double[]   W2 = [20, -20];           // [h1->y, h2->y]
double     b2 = -10;

var hiddenLayer = new Layer([
    new([W1[0, 0], W1[1, 0]], b1[0]), // h1
    new([W1[0, 1], W1[1, 1]], b1[1])
]);
var outputLayer = new Layer([new(W2, b2)]);

var network = new Network(hiddenLayer, outputLayer);

foreach (var inp in  inputs)
{
    var yhat = network.FeedForward(inp);
    var cls = yhat > 0.5 ? 1 : 0;
    Console.WriteLine($"Expected: {outputs[Array.IndexOf(inputs, inp)]}, Classified: {cls}");
}