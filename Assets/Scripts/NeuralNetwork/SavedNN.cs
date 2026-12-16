using System.Collections.Generic;
using System;
using UnityEngine;

public enum ActivationFunction
{
    ScaledTanh,
    Sigmoid,
    Tanh,
    ReLU,
    LeakyReLU
}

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
    [Header("General")]
    public string neuralNetworkName;
    public float cost;
    public float successRate;
    public float trainingTime;

    [HideInInspector] public float[] weights;
    [HideInInspector] public float[] biases;
    [HideInInspector] public int numWeights;
    [HideInInspector] public int numBiases;
    [HideInInspector] public int maxNeurons;

    [Header("Configuration")]
    public int inputs;
    public int outputs;
    public int numBatches;
    public int puzzlesPerBatch;
    public ActivationFunction activationFunction;
    public float learningRate;
    public List<hiddenLayerData> layers = new();
}
