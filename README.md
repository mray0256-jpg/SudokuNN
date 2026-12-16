# Sudoku Neural Network

A GPU-accelerated Sudoku neural network built from scratch using Unity and HLSL compute shaders. I implemented the training pipeline, backpropagation, and inference to explore both machine learning and general-purpose GPU programming.

<p align="center">
    <img src="Visuals/NN.gif" alt="NN Evaluation" width="800">
    <br>
</p>

## Overview

I'd seen plenty of chess bots and handwritten digit classifiers, but I hadn't seen many people attempt Sudoku with a neural network. I figured it would be an interesting way to learn the mathematics behind neural networks while experimenting with general-purpose GPU programming.

Sudoku turned out to be considerably more interesting than I anticipated. Much of the challenge came from deciding what information to give the network in the first place.

The project supports:
- GPU-accelerated training, inference, and backpropagation.
- Configurable hidden layers, activation functions, learning rates, and batch sizes through Unity ScriptableObjects.
- Real-time visualization of network predictions, training loss, and accuracy.
- Custom puzzle catalogues and dataset baking through Unity editor tools.

## Results

| Metric | Result |
|--------|--------|
| Cell prediction accuracy (Mixed difficulty) | 90% |
| Cell prediction accuracy (Easy puzzles) | 95% |
| Puzzle throughput | ~5200 puzzles/s |
| Training dataset | [Kaggle Dataset](https://www.kaggle.com/datasets/radcliffe/3-million-sudoku-puzzles-with-ratings) |

Tested in the Unity Editor on a Lenovo Legion laptop with an Intel Core i9 and NVIDIA GeForce RTX 4060 Laptop GPU.

Accuracy measures the percentage of correct moves attempted by the network. During evaluation, the network selects its most confident prediction, updates the board, and repeats until it completes the puzzle or makes a mistake.
Training throughput measures puzzles processed during training, including CPU data preparation and GPU computation.

## Implementation

### Neural Network Evolution

Consider how you might represent a Sudoku puzzle for a basic feedforward neural network. Do you evaluate the entire board simultaneously, or evaluate each cell individually?
I tried both. The first failed rather spectacularly.
My original implementation represented each cell using nine binary inputs, one for each possible digit. Across 81 cells, this resulted in 729 inputs and 729 outputs, with softmax applied independently to each group of nine output neurons.

I experimented with accepting every prediction simultaneously and accepting only the most confident prediction before reevaluating the board.
Both approaches produced essentially the same result. The network settled around a uniform probability distribution of 1/9 for each digit. It had become remarkably good at guessing.

### Reducing the Input Space
My next approach was to evaluate each unsolved cell independently, supplying only the cells that directly constrain it.

<p align="center">
  <img src="Visuals/RelevantCells.png" alt="Relevant Cells" width="650">
  <br>
  <em>Directly relevant cells.</em>
</p>

Each cell shares a row, column, or box with 20 unique peers. Encoding each peer using nine binary values reduced the input space to 180 neurons and the output space to nine.
Each unsolved cell becomes an independent training sample, allowing hundreds of cells from multiple puzzles to be evaluated in parallel. 
This worked considerably better and became the basis of my final implementation.

### Curriculum Learning

Training exclusively on incomplete Sudoku puzzles proved difficult, particularly during early training.
I experimented with progressively revealing fewer cells from the completed puzzle as training progressed. Early batches contain mostly solved puzzles, allowing the network to learn basic relationships before encountering increasingly ambiguous inputs.

Once the curriculum reaches a configurable threshold, training continues using the original puzzles.
Because puzzles contain different numbers of unsolved cells, I weight each sample by the reciprocal of its puzzle's unsolved cell count. This gives each puzzle equal influence over the resulting batch gradient.

## GPU Implementation

Writing the neural network from scratch was partly an excuse to experiment with advanced compute shaders. It wound up being my favorite part of the project.
The entire training and inferencing pipeline is implemented using six compute kernels:

|Kernel |Responsibility|
|----------|-------------------------|
|evaluateLayer|	Forward propagation during inference|
|evaluateTrainingLayer|	Forward propagation with activation storage|
|evaluateCost|	Softmax, cross-entropy, and output gradients|
|costSampleReduction	|Parallel reduction of batch loss|
|backPropagateDelta|	Propagation of gradients through hidden layers|
|backPropagateWeightsAndBiases|	Gradient accumulation and parameter updates|

- [GPU Implementation — HLSL](Assets/Scripts/NeuralNetwork/NN.compute)
- [CPU Implementation — C#](Assets/Scripts/NeuralNetwork/SudokuNN.cs)
- [NN Configuration](Assets/Scripts/NeuralNetwork/SavedNN.cs)

### Dynamic Network Architecture

One of the more interesting challenges was supporting arbitrary hidden layer counts and widths without writing a separate shader for every network configuration.
I packed weights, biases, and activations into contiguous GPU buffers. Each layer stores its dimensions and offsets into these buffers.

```hlsl
//startingActivationIndex is the sum of the user inputs and all preceding layer neuron counts
//startingWeightIndex is a sum of all previous inputs * outputs
struct hiddenLayerData
{
    int startingActivationIndex;
    int startingWeightIndex;
    int startingBiasIndex;
    
    int numHiddenInputs;
    int numHiddenOutputs;
};
StructuredBuffer<hiddenLayerData> layerData;
```

This allows a single kernel to evaluate any fully connected layer using dynamically supplied indexing information.
For example, weights are stored in input-major order:

```hlsl

//helpers
float getWeight(int inputNum, int outputNum, int startingIndex, int numHiddenOutputs)
{
    int idx = outputNum + inputNum * numHiddenOutputs + startingIndex;
    return weights[idx];
}

float getBias(int outputNum, int startingIndex)
{
    int idx = outputNum + startingIndex;
    return biases[idx];
}
```
Adjacent output neurons access consecutive weights for a given input. The CPU calculates layer offsets once during initialization, leaving the GPU to handle the actual computation.
During inference, two buffers alternate between layer inputs and outputs. Training requires retaining intermediate activations for backpropagation, so each sample instead receives a contiguous region containing all of its activations.

### Softmax and Cross-Entropy

Each training sample produces nine raw logits representing the possible digits.
I initially calculated softmax independently for each output neuron. This meant recalculating the same maximum logit and exponential sum nine times per cell.
Since Sudoku conveniently limits the output space to nine digits, I could instead assign one thread to each cell and calculate the shared terms once.

```hlsl
float sumExp = 0.0;

[unroll]
for (int i = 0; i < 9; i++)
{
    logits[i] = exp(logits[i] - maxLogit);
    sumExp += logits[i];
}
```

Subtracting the maximum logit keeps the exponential calculation numerically stable.
Combining softmax with categorical cross-entropy also simplifies the output gradient considerably:

```hlsl
float probability = logits[i] * invSum;

writeDeltas[index] =
    (probability - correctAnswers[index]) * weight;
```

The revised implementation reduces the number of explicit exponential evaluations from 90 to nine per sample.

### Parallel Loss Reduction
I wanted to display average training loss at configurable intervals without transferring every sample's loss back to the CPU.

This wound up being a good opportunity to apply some synchronization techniques I'd encountered while learning about FFT butterfly algorithms.
A single thread group first accumulates partial sums across the batch. These are then stored in group-shared memory and combined through a tree reduction.

```hlsl
groupshared float batchLossScratch[THREAD_COUNT];

//Later inside loss kernel:

batchLossScratch[threadID] = localLoss;

GroupMemoryBarrierWithGroupSync();

for (uint stride = THREAD_COUNT / 2; stride > 0; stride /= 2)
{
    if (threadID < stride)
    {
        batchLossScratch[threadID] +=
            batchLossScratch[threadID + stride];
    }

    GroupMemoryBarrierWithGroupSync();
}
```
Each iteration halves the number of active additions. Synchronization barriers ensure that every thread has finished writing its partial sum before the next iteration begins.

With 256 threads, the reduction takes eight stages. The resulting average is retrieved using asynchronous GPU readback, transferring a single float to the CPU.

### Backpropagation
Backpropagation is split into two kernels. One propagates activation gradients through the network, while the other accumulates gradients across the batch and updates individual weights and biases using stochastic gradient descent.

I use ping-pong buffers for both parameter updates and intermediate gradients. This preserves the previous parameter values throughout backpropagation and prevents threads from reading partially updated data.

Weights and biases remain GPU-resident throughout training and are retrieved asynchronously when training finishes.

### Activation Functions
I wanted users to be able to experiment with different activation functions directly through the Unity Inspector.
I implemented five activation functions using local shader variants.
```hlsl
#pragma multi_compile_local _ ACT_SIGMOID ACT_TANH ACT_RELU ACT_LEAKY_RELU

float activate(float x)
{
#if defined(ACT_SIGMOID)
    return 1.0 / (1.0 + exp(-x));

#elif defined(ACT_TANH)
    return tanh(x);

#elif defined(ACT_RELU)
    return max(0.0, x);

#elif defined(ACT_LEAKY_RELU)
    return max(0.01 * x, x);

#else
    return tanh(x) * 0.5 + 0.5;
#endif
}
```

Each variant implements both the activation function and its corresponding derivative. All five derivatives can be calculated using the stored activation, avoiding an additional buffer for pre-activation values.
Hidden layers use Xavier or He initialization depending on the selected activation function.

## Experiments

Here were the results I got for each of the available functions, all trained with the same 10000 batches at 10 puzzles per batch and accuracy under 3 different learning rates:

| Function | 0.1 | 0.01 | 0.005 | Puzzles/Sec |
|--------|----|----|----|--------|
| Sigmoid | 90% | 17% | 13% | 5219.2 |
| Scaled Tanh | 90% | 29% | 12% | 5282.6 |
| Tanh | 90.5% | 87% | 79% | 5208.3 |
| ReLU | 90% | 90% | 25% | 5252.0 |
| Leaky ReLU | 90% | 89.5% | 24% | 5291.1 |

Uniform random guessing produces an expected accuracy of approximately 11.1%.

I was surprised by how sensitive some of these functions were to the learning rate. Ordinary Tanh performed relatively consistently across all three configurations, while Sigmoid and Scaled Tanh struggled considerably at lower learning rates.
What frustrated me more, however, was how consistently the successful configurations plateaued around 90%.

### Why 90%?
After experimenting with learning rates, layer sizes, and activation functions, I started questioning whether the network actually had enough information to solve the remaining cells.

A separate evaluation of the trained ReLU network across 1,000 unseen puzzles produced some interesting results.
| Metric	| Result|
|--------------------|--------|
|Correct attempted moves|	8,041|
|Incorrect attempted moves	|949|
|Incorrect moves violating Sudoku constraints|	0|
|Incorrect moves with a naked single available|	0|
|Incorrect moves with a hidden single available	|949|
|Completely solved puzzles	|51|

This was recorded by identifying during evaluation what happened at an incorrect move. More specifically, I checked the board for any hidden or naked singles.

A naked single occurs when only one digit can legally occupy a cell. The network has all the information necessary to identify this from its 20 neighboring cells.
A hidden single occurs when a digit has only one possible location within a row, column, or box, even though that location has multiple legal candidates.

Recognizing a hidden single can require information about the constraints affecting neighboring cells. Some of those constraints lie entirely outside the network's input space.
More advanced techniques make this limitation even clearer.

<p align="center">
    <img src="Visuals/wWingExample.png" alt="Sudoku W-Wing example" width="600">
    <br>
    <em>
        A <a href="https://sudoku.coach/en/learn/w-wing">W-Wing</a>
        demonstrates how indirectly related cells can constrain one another.
    </em>
</p>

Ironically, the decision that made the network start learning in the first place also limited what it could eventually learn.

One of the implementations I had considered was supplying inputs with candidate information instead of solely correct answers.
When considering it I suspected the neural net would get confused between candidates and revealed cells, and decided to end the project before coming up with a solution.

If I revisit this project, I'd be interested in experimenting with graph-based neural networks. Representing cells as nodes and exchanging information between neighboring cells would allow constraints to propagate beyond each cell's immediate neighborhood.
One particularly interesting example is Recurrent Relational Networks, which applies this approach to Sudoku.

### Board Rendering
Although considerably simpler than the neural network, I'm quite fond of the board renderer.

The grid, alternating tile colors, borders, selection highlighting, and animated feedback are generated procedurally in a fragment shader.
The CPU maintains a structured buffer containing an eight-byte record for each cell, consisting of a bitmask of its current flags and a timestamp. The fragment shader uses these values to determine cell appearance and animate transitions.

- [Board Shader](Assets/Scripts/Board/BoardShader.shader) 
- [Board Renderer](Assets/Scripts/Board/BoardRenderer.cs)

## Running the Project

1. Clone the repository with Git LFS installed.
2. Open the project using Unity 6000.2.10f1.
3. Open `Assets/Scenes/SudokuScene.unity`.
4. Enter Play Mode.

### Evaluating a network
Press Evaluate Network to watch the included pretrained network attempt puzzles. Press the button again to stop evaluation.

The SudokuNeuralNetTest GameObject exposes evaluation speed, starting puzzle ID, and training visualization settings.

### Training your own network

1. Duplicate the included DefaultNN ScriptableObject.
2. Configure hidden layer widths, activation function, learning rate, and batch settings.
3. Assign the new asset to the Neural Net field on SudokuNeuralNetTest.
4. Enter Play Mode and press Train Network.
   
Training initializes new parameters and saves the resulting weights and biases to the assigned ScriptableObject.
Keep the input size at 180 and the final output layer at nine when using the existing Sudoku encoding.
Feel free to try beating my accuracy.

### Creating a puzzle catalogue
The editor tool under Tools → Bake Puzzleset generates a serialized puzzle catalogue from the included CSV dataset. Users can specify the catalogue size and filter for easy puzzles.

Assign the resulting catalogue to the SudokuBoard GameObject.

- [Dataset Baker](Assets/Editor/SudokuBaker.cs) 
- [Puzzle Catalogue](Assets/GameData/SudokuCatalogue.cs)
  
## References
- [3 Million Sudoku Puzzles with Ratings — Kaggle](https://www.kaggle.com/datasets/radcliffe/3-million-sudoku-puzzles-with-ratings)
- [Recurrent Relational Networks — Palm et al., NeurIPS 2018](https://papers.nips.cc/paper_files/paper/2018/hash/b9f94c77652c9a76fc8a442748cd54bd-Abstract.html)
- [W-Wing — Sudoku Coach](https://sudoku.coach/en/learn/w-wing)
- [3Blue1Brown](https://www.youtube.com/watch?v=aircAruvnKk&list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)
