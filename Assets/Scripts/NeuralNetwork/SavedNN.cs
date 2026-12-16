using System.Collections.Generic;
using System;
using UnityEngine;

public enum trainingType
{
    singleIteration,
    cellIteration
};

public enum inputModelNN
{
    basic,
    candidates,
    reducedCandidates
};

[Serializable]
public struct hiddenLayerData
{
    [HideInInspector] public int startingActivationIndex;
    [HideInInspector] public int startingWeightIndex;
    [HideInInspector] public int startingBiasIndex;

    public int numHiddenInputs;
    public int numHiddenOutputs;
};

[CreateAssetMenu(fileName = "SavedNN", menuName = "Scriptable Objects/SavedNN")]
public class SavedNN : ScriptableObject
{
    //[Header("General")]
    public string neuralNetworkName;
    public float cost;
    public float successRate;
    public float trainingTime;

    [HideInInspector] public float[] weights;
    [HideInInspector] public float[] biases;
    [HideInInspector] public int numWeights;
    [HideInInspector] public int numBiases;
    [HideInInspector] public int maxNeurons;
    [HideInInspector] public int successfulTrials;
    [HideInInspector] public int totalTrials;

    //[Header("Training Data")]
    public int inputs;
    public int outputs;
    public int numBatches;
    public int puzzlesPerBatch;
    public int costModel;
    public inputModelNN inputModel;
    public float learningRate;
    public List<hiddenLayerData> layers = new();
}
