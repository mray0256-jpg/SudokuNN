# Sudoku Neural Network

An intro neural net project with the goal of learning NN techniques such as backpropagation, batching, and cross-entropy, as well as GPGPU practices.

**C# · HLSL · Unity · Compute Shaders**


<p align="center">
    <img src="Visuals/NN.gif" alt="NN Evaluation" width="800">
    <br>
</p>

## Overview

I chose Sudoku because I've seen chess bots and hand-drawn number identifying neural nets and thought sudoku would be something unique and interesting. It turned out to have a lot more depth than I expected in both delivering information to the network and getting the network to understand the information presented.

The Unity project allows for a user to complete a Sudoku puzzle or a neural net. The project contains a few pre-trained networks as Unity Scriptable Objects. I tried to make it easy for a user to create their own networks and see if they can get a better accuracy score than mine. There are also multiple different puzzle catalogues available for testing with different amounts of puzzles and difficulties. A user can create their own data set from Tools -> Bake Puzzleset which will allow specific parameters. 

To test or train a neural net, simply hook a NN scriptable object up to the SudokuNeuralNet game object's Neural Net field. On the board game object, you can specify which catalogue to use. Then, press the train button, and once a net is trained you can evaluate it. Users can also specify evaluation display time in the SudokuNeuralNet game object, as well as whether to continuously test and chart result or only test when the user says to do so. 

## Results

| Metric | Result | Description |
|--------|--------|-------------|
| Cell prediction accuracy (Any puzzle) | 87% | Used 'DefaultNN' Configuration and 350k puzzle set. |
| Cell prediction accuracy (Easy puzzles) | 95% | Used 'EasyNN' Configuration and Easy200k puzzle set. |
| Puzzle throughput | ~2,500 puzzles/s | This was achieved with 10 puzzles per batch. |
| Training dataset | [Kaggle Dataset](https://www.kaggle.com/datasets/radcliffe/3-million-sudoku-puzzles-with-ratings) | Kaggle's online dataset. License is CC0: Public domain. |
| Hardware | NVidia GeForce RTX 4060, Lenovo Legion i9 laptop. | I only tested in the Unity editor itself. |

Note: the accuracy results are per cell, not per puzzle. Interestingly, the per-puzzle success rate goes up drastically as the number of extra initial positions is increased. While that may seem obvious, the easy puzzle set guarantees basic elimination techniques; meaning, on easy puzzles even without any extra revealed cells the neural net should have all the information necessary to solve more cells. It fails due to overconfidence on incorrect cells; evaluation simply chooses the cell with the highest confidence.

## Implementation

### Neural Network Evolution

Consider for a moment how you might represent a sudoku puzzle for a basic neural net. First, do we represent the whole board in one net, or each cell as a net? I actually tried both, and found representing a whole board to fail catastrophically. To represent the board, I used 9 inputs per cell, representing each possible number discretely, multiplied by 81 cells, to yield 729 input fields. All were either 1 or 0. The output was also 729, but would be a confidence between 0-1. The sum of the local 9 outputs, the same cell, would be 1. So, the neural net would choose a best number of the nine possible.

To actually result in something actionable, I could either: accept the cell with the highest single-number confidence, or apply all highest confidences simultaneously. Interestingly, both resulted in the same issue: completely random numbers. The scaled logits would assign the 9 possibilities a probability of 1/9 because that resulted in the lowest loss they could figure out. In other words, they got stuck at a local min or perhaps an 729-dimensional saddle point.

After this, I modified the network to work per cell. Instead of giving each cell the whole board, I gave them the most relevant cells.

<p align="center">
  <img src="Visuals/RelevantCells.png" alt="Relevant Cells" width="650">
  <br>
  <em>Directly relevant cells.</em>
</p>

Now, there were 20 cell inputs times nine possible numbers, so 180 inputs per cell. The output became nine probabilities now. I used the same criteria to select a winner: highest single-number confidence. This worked much better, and wound up being my final solution. It performed worse than I'd hoped, but >85% meant it was certainly learning. 

### Neural Network Integration

While I learned a lot about neural networks, this project significantly grew my GPGPU skills. I wanted to write my own training compute shader, and allowed arbitrary layers, inputs, and outputs; as well as user-specified evaluation methods.
In the end, I found the most difficult part of coding the NN on the GPU to be allowing for dynamic inputs, outputs, and hidden layer sizes. I achieved this by packing a StructuredBuffer called layerData with hiddenLayerData structs,

### Dynamic GPU Programming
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

I could now abstract parsing with nice functions: 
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
The tradeoff was making the CPU side more complex. Thankfully, after building these I only needed to bookkeep the indices when assembling the layerData buffer once.

Next, for training, after a layer is evaluated we want to determine cost. Evaluation is simple and independent; perfect for multithreading. Cost requires all of the independent threads to interact. This is where GPU coding requires some creativity.

```hlsl
#pragma kernel evaluateCost

//each thread handles a sample/cell
[numthreads(64, 1, 1)]
void evaluateCost(uint3 id : SV_DispatchThreadID)
{
    uint sample = id.x;
    hiddenLayerData d = layerData[currentHiddenLayer];
    int outputNeurons = d.numHiddenOutputs;
    if (sample >= (uint) numSamples)
        return;
    
    //runs for all outputs & writes their deriv of loss (i.e., output activation gradients)
    float currentLoss = 0.0;
    
    float weight = sampleTrainingWeights[sample];
    int cell = sample % 81;
    
    //loops through the 9 output neurons for a cell
    for (int neuronOutput = 0; neuronOutput < outputNeurons; neuronOutput++)
    {
        int index = outputNeurons * sample + neuronOutput;
        //approximation is scaled output via softmax instead of tanh
        float loss = 0.0;
        float correct = 0.0;

        //determineSimplifiedSoftmax returns the confidence of the current output, using a mask to filter out the others.
        //the correct variable is the mask, set to either 0 or 1
        float approximation = determineSimplifiedSoftMax(neuronOutput, d.startingActivationIndex, sample, outputNeurons, loss, correct);

        //instead of tanh the activation was soft max
        //derivatives of soft max * dLoss => approx - correct
        writeDeltas[index] = (approximation - correct) * weight;
        currentLoss += loss;
    }

    //turn sum into an average and record it
    sampleLosses[sample] = currentLoss * weight;
}
```

The next challenge was loss readback. I wanted the user to be able to read average loss after an arbitrary number of batches, and I wanted it to be efficient on the GPU. To do this, I wound up utilizing groupshared memory and syncing techniques I'd learned from FFT Butterfly algorithms. 
The idea was to continually sum ever other loss like a reverse binary tree until the result had one value. Groupshared memory allowed each added sum to be written into an array readable by other threads. GroupMemoryBarrierWithGroupSync() prevented race conditions where a thread read a sum before it was written.

```hlsl

RWStructuredBuffer<float> averageLoss;
groupshared float batchLossScratch[THREAD_COUNT];

#pragma kernel costSampleReduction

//only dispatch one group
//each thread calculates all samples corresponding to it
[numthreads(THREAD_COUNT, 1, 1)]
void costSampleReduction(uint threadID : SV_GroupIndex)
{
    //same parallel reduction idea but with samples instead of outputs now
    float localLoss = 0.0;
    
    //this will loop through all samples and add the output at threadID
    for (int sample = threadID; sample < numSamples; sample += THREAD_COUNT)
    {
        localLoss += sampleLosses[sample];
    }
    
    batchLossScratch[threadID] = localLoss;
    
    //parellel reduction
    GroupMemoryBarrierWithGroupSync();
    
    for (uint stride = THREAD_COUNT / 2; stride > 0; stride /= 2)
    {
        if (threadID < stride)
        {
            //add the two leaves
            batchLossScratch[threadID] += batchLossScratch[threadID + stride];
        }

        //ensure lossScratch is synchronized
        GroupMemoryBarrierWithGroupSync();
    }
    
    //finally, write loss
    if (threadID == 0)
    {
        //turn sum into an average and record it
        averageLoss[0] = batchLossScratch[0] / numPuzzles;
    }
}
```

Finally, for the actual backpropagation, the only interesting coding application is the use of ping-ponging buffers, which is very common in compute shaders. The idea is that an algorithm has a dedicated read and write buffer, because if they are the same buffer the program will run into race conditions where one element may have been modified before another thread attempts to read its value.
 
For other dynamic user ability, I decided to also add separate activation functions. To do this, I added multicompiling. 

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

Here were the results I got for each of the available functions, all trained with the same 10000 batches at 10 samples per batch and accuracy under 3 different learning rates:

| Function | 0.1 | 0.01 | 0.005 | Puzzles/Sec |
|--------|----|----|----|--------|
| Sigmoid | 90% | 17% | 13% | 5219.2 |
| Scaled Tanh | 90% | 29% | 12% | 5282.6 |
| Tanh | 90.5% | 87% | 79% | 5208.3 |
| ReLU | 90% | 90% | 25% | 5252.0 |
| Leaky ReLU | 90% | 89.5% | 24% | 5291.1 |

Note: Around 11% is when a NN equally guesses every number at 1/9 probability. 

- [Neural Network Implementation](Assets/Scripts/NeuralNetwork/SudokuNN.cs)
- [Network Serialization](Assets/Scripts/NeuralNetwork/SavedNN.cs)

### Neural Network



### GPU Parallelization

[Explain how you mapped the neural network operations onto the GPU,
how data is organized and transferred, and which operations benefit
from parallel execution.]

[Discuss any interesting optimization decisions or bottlenecks.]

- [Compute Shaders](Assets/Scripts/NeuralNetwork/NN.compute)

### Dataset Processing

- [Dataset Baker](Assets/Editor/SudokuBaker.cs)
- [Puzzle Catalogue](Assets/GameData/SudokuCatalogue.cs)

### Board Rendering

Although not particularly complicated, I am proud of the board renderer. It's fully made in a fragment shader with user ability to modify cell size, colors, and blocking. 
More interestingly, I used multi-compiling here as well to allow a StructuredBuffer of board data (e.g., correct tiles and when they were processed). 
On the CPU side, a StructuredBuffer of flags and when they were last trigged is updated whenever a cell is updated, and the GPU uses this to color tiles.

## Challenges and Limitations

The main limitation of the current state is that each cell only evaluates the *most* relevant cells, not *all* relevant cells. Here's an example of an advanced technique:

<p align="center">
  <img src="Visuals/wWingExample.png" alt="W-Wing Example" width="650">
  <br>
  <em>This shows a W-Wing, an advanced technique that abuses indirectly related cell behaviour. [W-Wing](https://sudoku.coach/en/learn/w-wing)</em>
</p>


In the current state of the project, it would be impossible for the neural network to learn this. After calling my implementation good enough, I researched other methods. 
The best method seems to be representing the inputs as a graph. I don't know enough about Neural Networks to know how to do this, but it seems incredibly powerful. I may experiment with it one day in the future.

## Running the Project

1. Clone the repository with Git LFS installed.
2. Open the project using Unity 6000.2.10f1.
3. Open `Assets/Scenes/SudokuScene.unity`.
4. Enter Play Mode.

[Explain the controls and how to run or train the network.]

## References

- [Dataset source]
- [Learning resources or algorithms that influenced the implementation]
