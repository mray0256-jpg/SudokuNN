using System.Collections.Generic;
using System.Collections;
using UnityEngine;
using UnityEngine.Rendering;
using XCharts.Runtime;
using UnityEngine.UI;
using TMPro;
using System;

#if UNITY_EDITOR
using UnityEditor;
#endif

public class SudokuNN : MonoBehaviour
{
    [SerializeField] private BoardManager bm;
    [SerializeField] private AlgorithmBasic algorithms;
    [SerializeField] private ComputeShader NN;
    [SerializeField] private SavedNN neuralNet;
    [SerializeField] private Button train;
    [SerializeField] private Button test;
    [SerializeField] private float displayTime;
    private bool debug = false;
    private bool resetParametersWhenTraining = true;
    public bool DEBUGCONTINUE = false;

    ComputeBuffer _Weights;
    ComputeBuffer _Biases;
    ComputeBuffer _HiddenLayerData;
   
    List<hiddenLayerData> layers;
    [SerializeField] private LineChart LossChart;
    [SerializeField] private BarChart successChart;
    [SerializeField] private TMP_Text difficultyText;
    [SerializeField] private int iterationsPerLossChart = 100;
    [SerializeField] public int testAtPuzzleID;
    [SerializeField] public int maxPuzzleID;

    private void Start()
    {
        ConfigureLossChart();
        initializeChart();
        train.onClick.AddListener(beginTraining);
        test.onClick.AddListener(beginAnimatedEvaluation);
    }
    private void OnDisable()
    {
        isAnimating = false;
        StopAllCoroutines();
        releaseEvaluationData();
        releaseTrainingData();
    }

    #region evaluation
    int evaluateLayerKernel;
    int[][] evaluationBoard;
    ComputeBuffer _Inputs;
    ComputeBuffer _Outputs;
    bool isAnimating;

    int solvedCells = 0;
    int startingUnsolved = 1;
    
    //0 = easy, 1 = med, 2 = hard
    int currentDifficulty = 0;

    //statistics
    int numPuzzlesCompleted = 0;
    float averageCompletion = 0;

    int numEasyPuzzles = 0;
    float averageEasyCompletion = 0;

    int numMedPuzzles = 0;
    float averageMediumCompletion = 0;

    int numHardPuzzles = 0;
    float averageHardCompletion = 0;

    int numCellsCompleted = 0;
    int numCellsSolved = 0;

    void beginAnimatedEvaluation()
    {
        if(isAnimating)
        {
            isAnimating = false;
        }
        else if(!isTraining)
        {
            isAnimating = true;
            StartCoroutine(animatedEvaluation());
        }
    }

    IEnumerator animatedEvaluation()
    {
        if (debug) Debug.Log("Beginning animated evaluation.");
        evaluateLayerKernel = NN.FindKernel("evaluateLayer");
        layers = neuralNet.layers;

        int numLayers = neuralNet.layers.Count;
        int maxOutputs = neuralNet.maxNeurons;
        int evaluationSamples = 1;
        if (neuralNet.inputModel == inputModelNN.basic) evaluationSamples = 81;

        int bufferSize = evaluationSamples * maxOutputs;

        _Weights = new ComputeBuffer(neuralNet.numWeights, 4);
        _Weights.SetData(neuralNet.weights);

        _Biases = new ComputeBuffer(neuralNet.numBiases, 4);
        _Biases.SetData(neuralNet.biases);

        _HiddenLayerData = new ComputeBuffer(numLayers, 20);
        _HiddenLayerData.SetData(neuralNet.layers);

        _Inputs = new ComputeBuffer(bufferSize, 4);
        _Outputs = new ComputeBuffer(bufferSize, 4);

        NN.SetBuffer(evaluateLayerKernel, "layerData", _HiddenLayerData);
        NN.SetBuffer(evaluateLayerKernel, "weights", _Weights);
        NN.SetBuffer(evaluateLayerKernel, "biases", _Biases);

        NN.SetInt("numHiddenLayers", numLayers);
        NN.SetInt("numEvaluationSamples", evaluationSamples);

        bool nextPuzzle = true;
        int startingPuzzle = testAtPuzzleID;

        //core loop that runs until user pauses it
        while(isAnimating)
        {
            #region setBoard
            int evaluationInputs = 81;
            if(nextPuzzle)
            {
                //find new puzzle
                startingPuzzle = (startingPuzzle + 1) % maxPuzzleID;
                evaluationInputs = setEvaluationInputs(startingPuzzle);
                currentDifficulty = Mathf.CeilToInt(remap(bm.getDifficulty(startingPuzzle), 0f, 8.5f, 0f, 2f));
                bm.clearAllFlags();

                writeDifficulty(currentDifficulty);

                startingUnsolved = Mathf.Max(1, getUnsolvedCellsInBoard(evaluationBoard));
                solvedCells = 0;
            }
            else
            {
                //same puzzle
                evaluationInputs = setEvaluationInputs();
            }

            //inputs skip solved cells
            NN.SetInt("numEvaluationSamples", evaluationInputs);
            #endregion

            #region evaluationStage
            for (int layer = 0; layer < numLayers; layer++)
            {
                evaluateHiddenLayer(layer, evaluationInputs);
            }
            #endregion

            #region readback
            AsyncGPUReadbackRequest request = AsyncGPUReadback.Request(_Inputs);

            yield return new WaitUntil(() => request.done);

            if (request.hasError)
            {
                Debug.LogError("Results readback error!");
                releaseEvaluationData();
                yield break;
            }

            var data = request.GetData<float>();

            float bestOverallConfidence = float.NegativeInfinity;
            int bestOverallCell = -1;
            int bestOverallDigit = -1;

            //maps evaluated cells to their indices
            int startingIndex = 0;

            for (int cell = 0; cell < 81; cell++)
            {
                if (evaluationBoard[cell % 9][cell / 9] > 0) continue;

                int start = startingIndex;

                //current best guess for digit at specific cell
                float maxLogit = float.NegativeInfinity;

                for (int digit = 0; digit < 9; digit++) maxLogit = Mathf.Max(maxLogit, data[start + digit]);

                //denom
                float sumExp = 0f;
                for (int digit = 0; digit < 9; digit++) sumExp += Mathf.Exp(data[start + digit] - maxLogit);

                //find highest prob
                for (int digit = 0; digit < 9; digit++)
                {
                    float probability = Mathf.Exp(data[start + digit] - maxLogit) / sumExp;

                    if (probability > bestOverallConfidence)
                    {
                        bestOverallConfidence = probability;
                        bestOverallCell = cell;
                        bestOverallDigit = digit + 1;
                    }
                }

                startingIndex += 9;
            }

            if (bestOverallCell < 0)
            {
                Debug.LogError("Puzzle already solved.");
                releaseEvaluationData();
                yield break;
            }

            if (debug) Debug.Log($"Prediction: cell={bestOverallCell}, " + $"digit={bestOverallDigit}, " + $"confidence={bestOverallConfidence:F6}");

            //solves one cell at a time instead of the whole puzzle
            evaluationBoard[bestOverallCell % 9][bestOverallCell / 9] = bestOverallDigit;

            if(bm.RenderSingleInput(bestOverallCell % 9, bestOverallCell / 9, bestOverallDigit))
            {
                //correct cell
                if(debug) Debug.Log($"{bestOverallDigit} is the correct answer!");
                solvedCells++;

                numCellsSolved++;
                numCellsCompleted++;

                if (solvedCells == startingUnsolved)
                {
                    //puzzle is complete
                    if(debug) Debug.Log($"Puzzle #{numPuzzlesCompleted} complete!");
                    recordPuzzleResult();
                    nextPuzzle = true;
                }
                else
                {
                    //continue the puzzle
                    nextPuzzle = false;
                }
            }
            else
            {
                //incorrect cell
                if(debug) Debug.Log($"{bestOverallDigit} is NOT the correct answer!");
                numCellsCompleted++;
                recordPuzzleResult();
                nextPuzzle = true;
            }

            //pause between each cell evaluation

            //debug so user can manually trigger each iteration
            //yield return new WaitUntil(() => DEBUGCONTINUE);
            //DEBUGCONTINUE = false;
            if(!nextPuzzle) yield return new WaitForSeconds(displayTime);
            else yield return new WaitForSeconds(displayTime * 4);
            #endregion
        }

        //cleanup
        releaseEvaluationData();
    }

    void recordPuzzleResult()
    {
        //per puzzle vs per cell
        bool evaluatePerPuzzle = false;

        //record puzzle completion rate
        if(evaluatePerPuzzle)
        {
            float completionPercentage = (float)solvedCells / startingUnsolved;
            numPuzzlesCompleted++;
            averageCompletion += (completionPercentage - averageCompletion) / numPuzzlesCompleted;

            neuralNet.successRate = averageCompletion;
            float roundedValue = Mathf.Round(averageCompletion * 1000f) / 10f;

            //record data to chart visuals
            successChart.UpdateData(0, 0, roundedValue);

            switch (currentDifficulty)
            {
                case 0:
                    numEasyPuzzles++;
                    averageEasyCompletion += (completionPercentage - averageEasyCompletion) / numEasyPuzzles;
                    roundedValue = Mathf.Round(averageEasyCompletion * 1000f) / 10f;
                    successChart.UpdateData(0, 1, roundedValue);
                    break;
                case 1:
                    numMedPuzzles++;
                    averageMediumCompletion += (completionPercentage - averageMediumCompletion) / numMedPuzzles;
                    roundedValue = Mathf.Round(averageMediumCompletion * 1000f) / 10f;
                    successChart.UpdateData(0, 2, roundedValue);
                    break;
                case 2:
                    numHardPuzzles++;
                    averageHardCompletion += (completionPercentage - averageHardCompletion) / numHardPuzzles;
                    roundedValue = Mathf.Round(averageHardCompletion * 1000f) / 10f;
                    successChart.UpdateData(0, 3, roundedValue);
                    break;
                default:
                    Debug.Log("Recording unrecognized difficulty!");
                    break;
            }
        }
        else
        {
            averageCompletion = (float)numCellsSolved / numCellsCompleted;
            float roundedValue = Mathf.Round(averageCompletion * 1000f) / 10f;
            successChart.UpdateData(0, 0, roundedValue);
        }
        
    }

    void initializeChart()
    {
        successChart.ClearData();

        successChart.AddXAxisData("Overall");
        successChart.AddData(0, 0f);

        for (int i = 0; i < 3; i++)
        {
            if(i == 0) successChart.AddXAxisData($"Easy");
            if (i == 1) successChart.AddXAxisData($"Med");
            if (i == 2) successChart.AddXAxisData($"Hard");
            successChart.AddData(0, 0f);
        }

        var yAxis = successChart.EnsureChartComponent<YAxis>();

        yAxis.type = Axis.AxisType.Value;

        yAxis.minMaxType = Axis.AxisMinMaxType.Custom;
        yAxis.min = 0;
        yAxis.max = 100;

        yAxis.interval = 25f;
    }

    void writeDifficulty(int difficulty)
    {
        switch (difficulty)
        {
            case 0:
                difficultyText.text = "Puzzle Difficulty: Easy";
                break;
            case 1:
                difficultyText.text = "Puzzle Difficulty: Medium";
                break;
            case 2:
                difficultyText.text = "Puzzle Difficulty: Hard";
                break;
            default:
                difficultyText.text = "Puzzle Difficulty: ???";
                break;
        }
    }

    void evaluateNetwork()
    {
        if (debug) Debug.Log("Beginning evaluation.");
        evaluateLayerKernel = NN.FindKernel("evaluateLayer");
        layers = neuralNet.layers;

        int numLayers = neuralNet.layers.Count;
        int maxOutputs = neuralNet.maxNeurons;
        int evaluationSamples = 1;
        if (neuralNet.inputModel == inputModelNN.basic) evaluationSamples = 81;

        int bufferSize = evaluationSamples * maxOutputs;

        _Weights = new ComputeBuffer(neuralNet.numWeights, 4);
        _Weights.SetData(neuralNet.weights);

        _Biases = new ComputeBuffer(neuralNet.numBiases, 4);
        _Biases.SetData(neuralNet.biases);

        _HiddenLayerData = new ComputeBuffer(numLayers, 20);
        _HiddenLayerData.SetData(neuralNet.layers);

        _Inputs = new ComputeBuffer(bufferSize, 4);
        _Outputs = new ComputeBuffer(bufferSize, 4);

        NN.SetBuffer(evaluateLayerKernel, "layerData", _HiddenLayerData);
        NN.SetBuffer(evaluateLayerKernel, "weights", _Weights);
        NN.SetBuffer(evaluateLayerKernel, "biases", _Biases);

        NN.SetInt("numHiddenLayers", numLayers);
        NN.SetInt("numEvaluationSamples", evaluationSamples);

        int bestCandidateCell = 0;
        setBoardData(testAtPuzzleID, neuralNet.inputs, neuralNet.inputModel, out bestCandidateCell);

        if (debug) Debug.Log("Looping through layers!");
        for (int layer = 0; layer < numLayers; layer++)
        {
            evaluateHiddenLayer(layer, evaluationSamples);
        }
        AsyncGPUReadback.Request(_Inputs, RequestCompletedPuzzle);
    }
    void evaluateHiddenLayer(int layer, int evaluationSamples)
    {
        NN.SetInt("currentHiddenLayer", layer);
        NN.SetBuffer(evaluateLayerKernel, "inputData", _Inputs);
        NN.SetBuffer(evaluateLayerKernel, "outputData", _Outputs);

        hiddenLayerData d = layers[layer];

        int xDispatches = Mathf.CeilToInt(d.numHiddenOutputs / 8f);
        int yDispatches = Mathf.CeilToInt(evaluationSamples / 8f);

        NN.Dispatch(evaluateLayerKernel, xDispatches, yDispatches, 1);

        ComputeBuffer temp = _Inputs;
        _Inputs = _Outputs;
        _Outputs = temp;
    }

    #region input

    //depricated
    void setBoardData(int boardID, int inputs, inputModelNN inputType, out int bestCandidateCell)
    {
        if (inputType == inputModelNN.basic)
        {
            bestCandidateCell = -1;

            //needs one input per cell
            float[] inputBoard = new float[inputs * 81];

            evaluationBoard = bm.getStartingBoard(boardID);

            for (int i = 0; i < 81; i++)
            {

                int xIdx = i % 9;
                int yIdx = i / 9;

                algorithms.determinePeers(evaluationBoard, xIdx, yIdx).CopyTo(inputBoard, i * inputs);
            }

            _Inputs.SetData(inputBoard);
        }
        else
        {
            //for now, we just use the completed puzzle
            float[] inputBoard = new float[inputs];

            evaluationBoard = bm.getStartingBoard(boardID);

            if (inputType == inputModelNN.basic) inputBoard = convertBoardToBinary(evaluationBoard);
            else inputBoard = algorithms.determineCandidates(evaluationBoard);

            int bits = 0;
            int bestNumCandidates = 10;
            bestCandidateCell = 0;
            for (int i = 0; i < inputBoard.Length; i++)
            {
                if (inputBoard[i] == 1) bits++;
                if (i % 9 == 0)
                {
                    if (bits < bestNumCandidates && bits > 1)
                    {
                        bestCandidateCell = i;
                        bestNumCandidates = bits;
                    }
                    bits = 0;
                }
            }

            _Inputs.SetData(inputBoard);
        }
    }

    int setEvaluationInputs(int boardID = -1)
    {
        //boardID == -1 when continuing same puzzle.
        if(boardID >= 0)
        {
            evaluationBoard = bm.getStartingBoard(boardID);
        }

        List<float> inputBoard = new();
        int evaluationSamples = 0;

        for (int i = 0; i < 81; i++)
        {
            int xIdx = i % 9;
            int yIdx = i / 9;

            //cell is already solved
            if (evaluationBoard[xIdx][yIdx] > 0) continue;
            evaluationSamples++;
            algorithms.recordPeers(evaluationBoard, xIdx, yIdx, inputBoard);
        }

        _Inputs.SetData(inputBoard);
        return evaluationSamples;
    }

    int getUnsolvedCellsInBoard(int[][] board)
    {
        int unsolved = 0;
        for(int x = 0; x < 9; x++)
        {
            for(int y = 0; y < 9; y++)
            {
                if (board[x][y] < 1) unsolved++;
            }
        }
        return unsolved;
    }

    #endregion

    //only used in single-cell evaluation
    void RequestCompletedPuzzle(AsyncGPUReadbackRequest request)
    {
        if (request.hasError)
        {
            Debug.LogError("Weights readback error!");
            return;
        }

        var data = request.GetData<float>();

        float bestOverallConfidence = float.NegativeInfinity;
        int bestOverallCell = -1;
        int bestOverallDigit = -1;

        for (int cell = 0; cell < 81; cell++)
        {
            if (evaluationBoard[cell % 9][cell / 9] > 0) continue;

            int start = cell * 9;

            //current best guess for digit at specific cell
            float maxLogit = float.NegativeInfinity;

            for (int digit = 0; digit < 9; digit++) maxLogit = Mathf.Max(maxLogit, data[start + digit]);

            //denom
            float sumExp = 0f;
            for (int digit = 0; digit < 9; digit++) sumExp += Mathf.Exp(data[start + digit] - maxLogit);

            //find highest prob
            for (int digit = 0; digit < 9; digit++)
            {
                float probability =
                    Mathf.Exp(data[start + digit] - maxLogit) / sumExp;

                if (probability > bestOverallConfidence)
                {
                    bestOverallConfidence = probability;
                    bestOverallCell = cell;
                    bestOverallDigit = digit + 1;
                }
            }
        }

        if (bestOverallCell < 0)
        {
            Debug.Log("Puzzle already solved.");
            releaseEvaluationData();
            return;
        }

        if(debug) Debug.Log($"Prediction: cell={bestOverallCell}, " + $"digit={bestOverallDigit}, " + $"confidence={bestOverallConfidence:F6}");

        //solves one cell at a time instead of the whole puzzle
        evaluationBoard[bestOverallCell % 9][bestOverallCell / 9] = bestOverallDigit;

        /*
         * obsolete-solves the whole puzzle at once
        for (int cell = 0; cell < 81; cell++)
        {
            float highestConfidence = float.NegativeInfinity;
            int bestDigitIndex = 0;

            for (int digitIndex = 0; digitIndex < 9; digitIndex++)
            {
                int outputIndex = cell * 9 + digitIndex;
                float confidence = data[outputIndex];

                if (confidence > highestConfidence )
                {
                    highestConfidence = confidence;
                    bestDigitIndex = digitIndex;
                }
            }

            int row = cell / 9;
            int column = cell % 9;

            nnBoard[row][column] = bestDigitIndex + 1;
        }
        */
        if (debug) Debug.Log("Evaluation complete. Rendering puzzle.");
        bm.RenderAlgorithmInput(evaluationBoard);
        releaseEvaluationData();
    }

    void releaseEvaluationData()
    {
        _Inputs?.Release();
        _Inputs = null;

        _Outputs?.Release();
        _Outputs = null;

        _Weights?.Release();
        _Weights = null;

        _Biases?.Release();
        _Biases = null;

        _HiddenLayerData?.Release();
        _HiddenLayerData = null;
    }

    #endregion

    #region training
    ComputeBuffer _Activations;
    //ComputeBuffer _UnsolvedMask;
    //ComputeBuffer _UnsolvedCount;
    ComputeBuffer _UnsolvedWeights;
    ComputeBuffer _SampleLoss;
    ComputeBuffer _AverageLoss;
    ComputeBuffer _CorrectAnswers;
    ComputeBuffer _WriteDeltas;
    ComputeBuffer _ReadDeltas;
    ComputeBuffer _NewWeights;
    ComputeBuffer _NewBiases;
    
    float[] weights;
    float[] biases;

    float[] trainingCorrectAnswers;
    float[] trainingActivations;
    float[] sampleTrainingWeights;
    List<float> peerInputs; 

    int evaluateTrainingLayerKernel;
    int evaluateCostKernel;
    int costSampleReductionKernel;
    int backPropagateDeltaKernel;
    int backPropagateWeightsAndBiasesKernel;
    int maxSamples;
    int numSamples;
    int numBatches;
    bool isTraining = false;
    float loss;
    float startTrainingTime;

    void beginTraining()
    {
        if (!isTraining)
        {
            StartCoroutine(initializeNetwork());
        }
        else Debug.Log("Currently training!");
    }
    IEnumerator initializeNetwork()
    {
        isTraining = true;
        numBatches = neuralNet.numBatches;
        float learningRate = neuralNet.learningRate;
        startTrainingTime = Time.time;

        layers = neuralNet.layers;

        //first, create inputs
        int sizeOfWeights = 0;
        int sizeOfBiases = 0;

        int startingActivationIndex = 0;
        int startingWeightIndex = 0;
        int startingBiasIndex = 0;

        int inputs = 0;
        int outputs = neuralNet.inputs;

        //records total neurons in one sample
        int numPuzzles = neuralNet.puzzlesPerBatch;
        maxSamples = numPuzzles * 81;
        int sampleStride = outputs;
        int maxLayerWidth = neuralNet.inputs;

        //fill in layer data
        for (int layer = 0; layer < layers.Count; layer++)
        {
            hiddenLayerData d = layers[layer];

            inputs = outputs;
            outputs = d.numHiddenOutputs;
            d.numHiddenInputs = inputs;

            maxLayerWidth = Mathf.Max(maxLayerWidth, inputs, outputs);

            sizeOfWeights += inputs * outputs;
            sizeOfBiases += outputs;

            startingActivationIndex += inputs;

            d.startingActivationIndex = startingActivationIndex;
            d.startingWeightIndex = startingWeightIndex;
            d.startingBiasIndex = startingBiasIndex;

            startingWeightIndex += outputs * inputs;
            startingBiasIndex += outputs;

            sampleStride += outputs;
            layers[layer] = d;
        }

        weights = neuralNet.weights;
        biases = neuralNet.biases;

        neuralNet.numWeights = sizeOfWeights;
        neuralNet.numBiases = sizeOfBiases;
        neuralNet.maxNeurons = maxLayerWidth;

        bool generateNewWeights = neuralNet.weights == null || neuralNet.weights.Length != sizeOfWeights;
        bool generateNewBiases = neuralNet.biases == null || neuralNet.biases.Length != sizeOfBiases;

        if (generateNewWeights || resetParametersWhenTraining)
        {
            weights = new float[sizeOfWeights];
            initializeWeights();
        }
        else weights = neuralNet.weights;

        if (generateNewBiases || resetParametersWhenTraining) biases = new float[sizeOfBiases];
        else biases = neuralNet.biases;

        //generate fields
        trainingActivations = new float[sampleStride * maxSamples];
        trainingCorrectAnswers = new float[neuralNet.outputs * maxSamples];
        sampleTrainingWeights = new float[maxSamples];
        peerInputs = new List<float>(neuralNet.inputs);

        //move on to intializing compute buffers
        _HiddenLayerData = new ComputeBuffer(layers.Count, 20);
        _HiddenLayerData.SetData(layers.ToArray());

        _Activations = new ComputeBuffer(sampleStride * maxSamples, 4);
        int deltaCount = maxSamples * maxLayerWidth;
        _WriteDeltas = new ComputeBuffer(deltaCount, 4);
        _ReadDeltas = new ComputeBuffer(deltaCount, 4);

        _CorrectAnswers = new ComputeBuffer(neuralNet.outputs * maxSamples, 4);

        _UnsolvedWeights = new ComputeBuffer(maxSamples, 4);

        _SampleLoss = new ComputeBuffer(maxSamples, 4);
        _AverageLoss = new ComputeBuffer(1, 4);

        _Weights = new ComputeBuffer(sizeOfWeights, 4);
        _Weights.SetData(weights);

        _Biases = new ComputeBuffer(sizeOfBiases, 4);
        _Biases.SetData(biases);

        _NewWeights = new ComputeBuffer(sizeOfWeights, 4);
        _NewBiases = new ComputeBuffer(sizeOfBiases, 4);

        evaluateTrainingLayerKernel = NN.FindKernel("evaluateTrainingLayer");
        evaluateCostKernel = NN.FindKernel("evaluateCost");
        costSampleReductionKernel = NN.FindKernel("costSampleReduction");
        backPropagateDeltaKernel = NN.FindKernel("backPropagateDelta");
        backPropagateWeightsAndBiasesKernel = NN.FindKernel("backPropagateWeightsAndBiases");

        NN.SetInt("numHiddenLayers", layers.Count);

        //depricated--use compact samples, only sending unsolved cells
        //NN.SetInt("numSamples", maxSamples);

        NN.SetInt("sampleStride", sampleStride);

        NN.SetFloat("learningRate", learningRate);

        //set buffers
        #region setBuffers
        NN.SetBuffer(evaluateTrainingLayerKernel, "layerData", _HiddenLayerData);
        NN.SetBuffer(evaluateCostKernel, "layerData", _HiddenLayerData);
        NN.SetBuffer(backPropagateDeltaKernel, "layerData", _HiddenLayerData);
        NN.SetBuffer(backPropagateWeightsAndBiasesKernel, "layerData", _HiddenLayerData);

        NN.SetBuffer(evaluateTrainingLayerKernel, "activations", _Activations);
        NN.SetBuffer(evaluateCostKernel, "activations", _Activations);
        NN.SetBuffer(evaluateCostKernel, "sampleLosses", _SampleLoss);
        NN.SetBuffer(evaluateCostKernel, "correctAnswers", _CorrectAnswers);
        NN.SetBuffer(evaluateCostKernel, "sampleTrainingWeights", _UnsolvedWeights);
        NN.SetBuffer(costSampleReductionKernel, "sampleLosses", _SampleLoss);
        NN.SetBuffer(costSampleReductionKernel, "averageLoss", _AverageLoss);
        NN.SetBuffer(backPropagateDeltaKernel, "activations", _Activations);
        NN.SetBuffer(backPropagateWeightsAndBiasesKernel, "activations", _Activations);

        setWeightsAndBiases();
        #endregion

        if (debug) Debug.Log("Intialization complete. Beginning training.");

        clearChart();
        for (int i = 0; i < neuralNet.numBatches; i++)
        {
            setTrainingData(i, neuralNet.numBatches, sampleStride, neuralNet.inputModel);
            trainNetwork(layers.Count, i);
            if (i % 10 == 0) yield return null;
        }

        getTrainedWeightsAndBiases();
    }

    //function runs once per batch
    void trainNetwork(int numLayers, int iter)
    {
        //first, evaluate sample
        for (int i = 0; i < numLayers; i++) evaluateTrainingLayer(i);

        //just to be sure
        NN.SetInt("currentHiddenLayer", numLayers - 1);
        NN.SetBuffer(evaluateCostKernel, "writeDeltas", _ReadDeltas);

        NN.Dispatch(evaluateCostKernel, Mathf.CeilToInt(numSamples / 64f), 1, 1);

        /*
        if (iter % iterationsPerLossChart == 0 || iter == numBatches - 1)
        {
            AsyncGPUReadback.Request(_ReadDeltas, RequestDeltasReceived);
        }
        */

        if (iter % iterationsPerLossChart == 0 || iter == numBatches - 1) getLoss(iter);

        //finally, backpropagate layer
        for (int i = numLayers - 1; i >= 0; i--) backPropagateLayer(i);

        //save new weights and biases
        (_Weights, _NewWeights) = (_NewWeights, _Weights);
        (_Biases, _NewBiases) = (_NewBiases, _Biases);

        setWeightsAndBiases();
    }

    #region delete

    void RequestDeltasReceived(AsyncGPUReadbackRequest request)
    {
        if (request.hasError)
        {
            Debug.LogError("Deltas readback error!");
            return;
        }

        int numZero = 0;
        int numOther = 0;

        var data = request.GetData<float>();
        for (int i = 0; i < data.Length; i++)
        {
            if (data[i] == 0) numZero++;
            else numOther++;
        }

        Debug.Log("NumZero: " + numZero);
        Debug.Log("NumOther: " + numOther);
    }

    #endregion

    //TODO
    void trainCellIterationNetwork(int numLayers, int iter)
    {
        //first, evaluate sample
        for (int i = 0; i < numLayers; i++) evaluateTrainingLayer(i);

        //just to be sure
        NN.SetInt("currentHiddenLayer", numLayers - 1);
        NN.SetBuffer(evaluateCostKernel, "writeDeltas", _ReadDeltas);

        NN.Dispatch(evaluateCostKernel, maxSamples, 1, 1);

        if (iter % iterationsPerLossChart == 0 || iter == numBatches - 1) getLoss(iter);

        //finally, backpropagate layer
        for (int i = numLayers - 1; i >= 0; i--) backPropagateLayer(i);

        //save new weights and biases
        (_Weights, _NewWeights) = (_NewWeights, _Weights);
        (_Biases, _NewBiases) = (_NewBiases, _Biases);

        setWeightsAndBiases();
    }


    void evaluateTrainingLayer(int layer)
    {
        NN.SetInt("currentHiddenLayer", layer);
        hiddenLayerData d = layers[layer];

        int xDispatches = Mathf.CeilToInt(d.numHiddenOutputs / 8f);
        int yDispatches = Mathf.CeilToInt(numSamples / 8f);

        NN.Dispatch(evaluateTrainingLayerKernel, xDispatches, yDispatches, 1);
    }

    void backPropagateLayer(int layer)
    {
        //set ping-pong buffers
        NN.SetBuffer(backPropagateDeltaKernel, "writeDeltas", _WriteDeltas);
        NN.SetBuffer(backPropagateWeightsAndBiasesKernel, "writeDeltas", _WriteDeltas);

        NN.SetBuffer(backPropagateDeltaKernel, "readDeltas", _ReadDeltas);
        NN.SetBuffer(backPropagateWeightsAndBiasesKernel, "readDeltas", _ReadDeltas);

        //first delta kernel
        NN.SetInt("currentHiddenLayer", layer);
        hiddenLayerData d = layers[layer];

        int xDispatches = Mathf.CeilToInt(d.numHiddenInputs / 8f);
        int yDispatches = Mathf.CeilToInt(numSamples / 8f);

        NN.Dispatch(backPropagateDeltaKernel, xDispatches, yDispatches, 1);

        //then weights & biases kernel
        yDispatches = Mathf.CeilToInt(d.numHiddenOutputs / 8f);
        NN.Dispatch(backPropagateWeightsAndBiasesKernel, xDispatches, yDispatches, 1);

        //finally ping-pong delta buffers
        ComputeBuffer temp = _WriteDeltas;
        _WriteDeltas = _ReadDeltas;
        _ReadDeltas = temp;
    }
    void getLoss(int trainingIter)
    {
        //has data already set
        NN.Dispatch(costSampleReductionKernel, 1, 1, 1);
        AsyncGPUReadback.Request(_AverageLoss, request => RequestLossReceived(request, trainingIter));
    }
    void RequestLossReceived(AsyncGPUReadbackRequest request, int trainingIter)
    {
        if (request.hasError)
        {
            Debug.LogError("Weights readback error!");
            return;
        }
        var data = request.GetData<float>();
        loss = data[0];
        //if (debug) Debug.Log($"Completed batch {trainingIter}. Training time: {Time.time}. Cost of batch: {loss}");
        chartLoss(loss, trainingIter);
    }

    void chartLoss(float loss, int trainingIteration)
    {
        if (float.IsNaN(loss) || float.IsInfinity(loss))
        {
            Debug.LogWarning($"Invalid loss at iteration {trainingIteration}: {loss}");
            return;
        }

        float MinimumDisplayedLoss = 1e-7f;

        if (trainingIteration == numBatches - 1)
        {
            neuralNet.cost = loss;
            neuralNet.trainingTime = Time.time - startTrainingTime;
        }

        // Avoids adding 0 in log chart
        float displayedLoss = Mathf.Max(loss, MinimumDisplayedLoss);
        LossChart.AddXAxisData(trainingIteration.ToString());

        //Add loss to serie index 0
        SerieData addedPoint = LossChart.AddData(0, Mathf.Log10(displayedLoss));
    }

    void clearChart()
    {
        LossChart.ClearData();
    }
    void ConfigureLossChart()
    {
        LossChart.ClearData();
        LossChart.DefaultSmoothLineChart();

        XAxis xAxis = LossChart.GetChartComponent<XAxis>(0);

        xAxis.type = Axis.AxisType.Category;

        xAxis.boundaryGap = false;
        YAxis yAxis = LossChart.GetChartComponent<YAxis>(0);

        yAxis.type = Axis.AxisType.Value;

        yAxis.minMaxType = Axis.AxisMinMaxType.Custom;

        yAxis.min = -7.0;
        yAxis.max = 1;

        yAxis.splitNumber = 5;

        Line lossLine = LossChart.GetSerie<Line>(0);

        lossLine.serieName = "Loss";
        lossLine.yAxisIndex = 0;

        LossChart.AnimationEnable(false);
        LossChart.ResetChartStatus();
        LossChart.RefreshChart();
    }
    void setWeightsAndBiases()
    {
        NN.SetBuffer(evaluateTrainingLayerKernel, "weights", _Weights);
        NN.SetBuffer(backPropagateDeltaKernel, "weights", _Weights);
        NN.SetBuffer(backPropagateWeightsAndBiasesKernel, "weights", _Weights);

        NN.SetBuffer(evaluateTrainingLayerKernel, "biases", _Biases);
        NN.SetBuffer(backPropagateWeightsAndBiasesKernel, "biases", _Biases);

        NN.SetBuffer(backPropagateWeightsAndBiasesKernel, "newWeights", _NewWeights);
        NN.SetBuffer(backPropagateWeightsAndBiasesKernel, "newBiases", _NewBiases);
    }
    void initializeWeights()
    {
        foreach (hiddenLayerData d in layers)
        {
            float limit = Mathf.Sqrt(6f / (d.numHiddenInputs + d.numHiddenOutputs));

            int numLayerWeights = d.numHiddenInputs * d.numHiddenOutputs;

            for (int localWeight = 0; localWeight < numLayerWeights; localWeight++)
            {
                int globalWeight = d.startingWeightIndex + localWeight;

                weights[globalWeight] = UnityEngine.Random.Range(-limit, limit);
            }
        }
    }

    void setTrainingData(int trainingID, int maxBatches, int sampleStride, inputModelNN inputType)
    {
        //for now, we just use the completed puzzle
        //int numActivations = sampleStride * maxSamples;
        int numPuzzles = maxSamples / 81;
        //float[] inputActivations = new float[numActivations];
        //float[] correctAnswers = new float[9 * maxSamples];

        //int[] unsolvedCounts = new int[numPuzzles];
        //int[] unsolvedMasks = new int[maxSamples];

        float t = (float)trainingID / maxBatches;

        //basic ease in cubic
        float u = t * t * t;
        //u = 0; if we don't want number of puzzles to increase
        u = t;//starts with all puzzles

        int maxUnlockedPuzzle = Mathf.Max(0, Mathf.FloorToInt((trainingID - 1) * u)) + 8;
        maxUnlockedPuzzle = Mathf.Max(maxUnlockedPuzzle, numPuzzles - 1);
        maxUnlockedPuzzle = Mathf.Min(maxUnlockedPuzzle, 9998);

        int maxStartID = maxUnlockedPuzzle - numPuzzles + 1;
        int startID = UnityEngine.Random.Range(0, maxStartID + 1);

        //int startID = UnityEngine.Random.Range(0, maxUnlockedPuzzle + 1);
        if (trainingID % iterationsPerLossChart == 0 && debug) Debug.Log("Range up to: " + maxUnlockedPuzzle);

        peerInputs.Clear();

        int sampleIdx = 0;

        for (int puzzle = 0; puzzle < numPuzzles; puzzle++)
        {
            int sampleID = startID + puzzle;
            int puzzleSampleStart = sampleIdx;

            int[][] board = bm.getStartingBoard(sampleID);
            int[][] completedBoard = bm.getCompletedBoard(sampleID);
            //float[] completedBinaryBoard = convertBoardToBinary(completedBoard);
            //float[] binaryBoard;
            switch (inputType)
            {
                //case (inputModelNN.candidates):
                //    binaryBoard = algorithms.determineCandidates(board);

                //    //forces specific cell evaluation based on num candidates
                //    completedBinaryBoard = collapseCompletedBoard(binaryBoard, completedBinaryBoard);

                //    binaryBoard.CopyTo(inputActivations, puzzle * sampleStride);
                //    completedBinaryBoard.CopyTo(correctAnswers, puzzle * 729);
                //    break;
                default:
                    revealArbitraryGivens(board, completedBoard, trainingID, maxBatches);
                    //binaryBoard = convertBoardToBinary(board);

                    break;
            }

            //reminder
            bool ignoreSolvedCells = true;
            if (ignoreSolvedCells)
            {
                //int[] unsolvedMask = new int[81];
                int numUnsolved = 0;

                for (int j = 0; j < 81; j++)
                {
                    int xIdx = j % 9;
                    int yIdx = j / 9;
                    bool unsolved = board[xIdx][yIdx] < 1;
                    //unsolvedMask[j] = unsolved ? 1 : 0;
                    if (!unsolved) continue;
                
                    numUnsolved++;

                    //record peers both only used when recording unsolved and doesn't create temporary memory
                    peerInputs.Clear();
                    algorithms.recordPeers(board, xIdx, yIdx, peerInputs);

                    int activationStart = sampleIdx * sampleStride;
                    peerInputs.CopyTo(trainingActivations, activationStart);

                    //puzzle * 81 leaves a spot for each cell, + sampleStride * j represents placing a network worth of activations at each matrix slice [sampleStride][sampleStride]... => [peers, restOfStride][peers, restOfStride]...
                    //algorithms.determinePeers(board, xIdx, yIdx).CopyTo(inputActivations, (puzzle * 81 + j) * sampleStride);

                    //reserve blocks of 9 for each sample, puzzle * 81 => cells * 9 => 9 bits per cell
                    //completedBinaryBoard[(j * 9)..((j + 1) * 9)].CopyTo(correctAnswers, (puzzle * 81 + j) * 9);

                    int answerStart = sampleIdx * neuralNet.outputs;

                    //reserve 0s
                    Array.Clear(trainingCorrectAnswers, answerStart, neuralNet.outputs);
                    int correctDigit = completedBoard[xIdx][yIdx] - 1;
                    trainingCorrectAnswers[answerStart + correctDigit] = 1f;
                    sampleIdx++;
                }

                //if (trainingID < 5 && puzzle == 0)
                //{
                //    Debug.Log($"Batch {trainingID}: unsolved = {numUnsolved}");
                //}
                
                float sampleWeight = 1f / numUnsolved;
                for (int sample = puzzleSampleStart; sample < sampleIdx; sample++)
                {
                    sampleTrainingWeights[sample] = sampleWeight;
                }

                //need to change unsolved indexing in the compute shader
                //unsolvedCounts[puzzle] = numUnsolved;
                //unsolvedMask.CopyTo(unsolvedMasks, puzzle * 81);
            }
        }

        //sampleIdx represents how many cells were valid
        numSamples = sampleIdx;

        _CorrectAnswers.SetData(trainingCorrectAnswers, 0, 0, numSamples * neuralNet.outputs);
        _Activations.SetData(trainingActivations, 0, 0, numSamples * sampleStride);
        _UnsolvedWeights.SetData(sampleTrainingWeights, 0, 0, numSamples);

        NN.SetInt("numSamples", numSamples);
        NN.SetInt("numPuzzles", numPuzzles);
    }

    void getTrainedWeightsAndBiases()
    {
        AsyncGPUReadback.Request(_Weights, RequestWeightsReceived);
    }

    void RequestWeightsReceived(AsyncGPUReadbackRequest request)
    {
        if (request.hasError)
        {
            Debug.LogError("Weights readback error!");
            return;
        }
        var data = request.GetData<float>();
        for (int i = 0; i < data.Length; i++)
        {
            weights[i] = data[i];
        }
        neuralNet.weights = weights;
        AsyncGPUReadback.Request(_Biases, RequestBiasesReceived);
    }

    void RequestBiasesReceived(AsyncGPUReadbackRequest request)
    {
        if (request.hasError)
        {
            Debug.LogError("Biases readback error!");
            return;
        }
        var data = request.GetData<float>();
        for (int i = 0; i < data.Length; i++)
        {
            biases[i] = data[i];
        }
        neuralNet.biases = biases;
        SaveNeuralNetwork();
        releaseTrainingData();
    }
    private void SaveNeuralNetwork()
    {
        isTraining = false;
    #if UNITY_EDITOR
        EditorUtility.SetDirty(neuralNet);
        AssetDatabase.SaveAssets();

        Debug.Log($"Saved neural network: {neuralNet.name}");
    #endif
    }
    void releaseTrainingData()
    {
        _Weights?.Release();
        _Weights = null;

        _Biases?.Release();
        _Biases = null;

        _HiddenLayerData?.Release();
        _HiddenLayerData = null;

        _WriteDeltas?.Release();
        _WriteDeltas = null;

        _ReadDeltas?.Release();
        _ReadDeltas = null;

        _CorrectAnswers?.Release();
        _CorrectAnswers = null;

        _SampleLoss?.Release();
        _SampleLoss = null;

        _AverageLoss?.Release();
        _AverageLoss = null;

        _UnsolvedWeights?.Release();
        _UnsolvedWeights = null;

        _NewWeights?.Release();
        _NewWeights = null;

        _NewBiases?.Release();
        _NewBiases = null;

        _Activations?.Release();
        _Activations = null;
    }
    #endregion

    #region other

    float[] convertBoardToBinary(int[][] board)
    {
        float[] binaryBoard = new float[729];

        for (int x = 0; x < 9; x++)
        {
            for (int y = 0; y < 9; y++)
            {
                int digit = board[x][y];
                if (digit < 1 || digit > 9)
                    continue;

                int cellIndex = y * 9 + x;
                int digitIndex = digit - 1;
                binaryBoard[cellIndex * 9 + digitIndex] = 1f;
            }
        }
        return binaryBoard;
    }


    //private int[] temp = new int[] { 0, 1, 2, 3, 4, 5, 6, 7, 8};
    void revealArbitraryGivens(int[][] board, int[][] completedBoard, int trainingID, int maxTrainingIterations)
    {
        //uses trainingID for a function
        //linearly interpolates first half of training samples to gradually reduce
        //lower bound threshold for range of extra givens
        //this trains the NN on mostly solved puzzles to progressively sparser puzzles
        float t = 1f - 2f * trainingID / maxTrainingIterations;
        t = Mathf.Clamp01(t);

        //temp
        //t = 0.8f;

        int minTarget = Mathf.RoundToInt(Mathf.Lerp(1f, 75f, t));
        int maxTarget = Mathf.RoundToInt(Mathf.Lerp(40f, 75f, t));

        int targetRevealed = UnityEngine.Random.Range(minTarget, maxTarget + 1);//upper bound exclusive

        List<int> emptyCells = new List<int>();

        for (int cell = 0; cell < 81; cell++)
        {
            int x = cell % 9;
            int y = cell / 9;

            if (board[x][y] < 1) emptyCells.Add(cell);
        }

        int currentRevealed = 81 - emptyCells.Count;

        //determine how many more cells after given should be revealed, if any
        int additionalToReveal = Mathf.Max(0, targetRevealed - currentRevealed);
        additionalToReveal = Mathf.Min(additionalToReveal, emptyCells.Count);

        //if(trainingID % 100 == 0) Debug.Log($"t: {t}, min: {minTarget}, max: {maxTarget}, target: {targetRevealed}, trainingID: {trainingID}");

        //shuffle empty
        for (int i = emptyCells.Count - 1; i > 0; i--)
        {
            int j = UnityEngine.Random.Range(0, i + 1);
            (emptyCells[i], emptyCells[j]) = (emptyCells[j], emptyCells[i]);
        }

        //reveal additionalToReveal
        for (int i = 0; i < additionalToReveal; i++)
        {
            int cell = emptyCells[i];
            int x = cell % 9;
            int y = cell / 9;

            board[x][y] = completedBoard[x][y];
        }

        //temp, forcibly removes the same cell set
        //if(additionalToReveal == 0) board[temp[trainingID % 9]][temp[trainingID % 9]] = -1;
    }

    //This function finds best cell(s) to evaluate next based on minimum candidates
    //currently NN performs poorly when using this method
    float[] collapseCompletedBoard(float[] binaryBoard, float[] completedBoard)
    {
        float[] newCompletedBoard = new float[729];
        int bestCandidateCell = 0;
        int bestNumCandidates = 10;
        int bits = 0;
        for(int i = 0; i < binaryBoard.Length; i++)
        {
            if (binaryBoard[i] == 1) bits++;
            if(i % 9 == 0)
            {
                if (bits < bestNumCandidates && bits > 1)
                {
                    bestCandidateCell = i;
                    bestNumCandidates = bits;
                }
                bits = 0;
            }
        }
        newCompletedBoard[bestCandidateCell] = completedBoard[bestCandidateCell];
        return newCompletedBoard;
    }

    float remap(float num, float min, float max, float newMin, float newMax)
    {
        return newMin + (num - min) * (newMax - newMin) / (max - min);
    }
    #endregion
}
