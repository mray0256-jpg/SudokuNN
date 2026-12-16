using UnityEngine;

[System.Serializable]
public struct SudokuGame
{
    public string completedBoard;
    public string initialBoard;
    public float difficulty;
};

[CreateAssetMenu(fileName = "SudokuCatalogue", menuName = "Scriptable Objects/SudokuCatalogue")]
public class SudokuCatalogue : ScriptableObject
{
    [HideInInspector]
    public SudokuGame[] games;
}
