using System.Collections.Generic;
using System.Globalization;
using System.Text;
using UnityEditor;
using UnityEngine;

public class SudokuBaker : EditorWindow
{
    private int numPuzzles;
    private bool forceEasyPuzzles;
    private string puzzlesetName;

    [MenuItem("Tools/Bake Puzzleset")]
    public static void ShowWindow()
    {
        GetWindow<SudokuBaker>("Catalogue Baker");
    }
    private void OnGUI()
    {
        numPuzzles = EditorGUILayout.IntField("Number of Puzzles", numPuzzles);
        forceEasyPuzzles = EditorGUILayout.Toggle("Force Easy Puzzles", forceEasyPuzzles);
        puzzlesetName = EditorGUILayout.TextField("Puzzle Set Name", puzzlesetName);

        if (GUILayout.Button("Generate"))
        {
            Bake(numPuzzles, forceEasyPuzzles, puzzlesetName);
        }
    }

    private static void Bake(int numPuzzles, bool forceEasy, string name)
    {
        //load CSV
        TextAsset csv = AssetDatabase.LoadAssetAtPath<TextAsset>("Assets/GameData/sudoku-500k.csv");
        if (csv == null)
        {
            Debug.Log("Sudoku catalogue not found!");
            return;
        }

        //create headers
        Dictionary<string, int> headerToIndex = new Dictionary<string, int>();
        List<SudokuGame> games = new List<SudokuGame>();
        string csvText = csv.text;
        string[] lines = csvText.Split('\n');
        if (lines.Length <= 1)
        {
            Debug.Log("Game catalogue empty!");
            return;
        }
        int currentLine = 0;
        bool inQuotes = false;

        string header = lines[currentLine];

        header = header.Trim();
        StringBuilder current = new StringBuilder();
        for (int i = 0; i < header.Length; i++)
        {
            char c = header[i];
            if (c == '"') inQuotes = !inQuotes;//state flips
            else if (c == ',')//check if in quotes, else add string to headerColumns
            {
                if (inQuotes)
                {
                    current.Append(c);
                }
                else
                {
                    headerToIndex.Add(current.ToString(), headerToIndex.Count);
                    current.Clear();
                }
            }
            else current.Append(c);
        }
        headerToIndex.Add(current.ToString(), headerToIndex.Count);
        currentLine++;

        //foreach((string head, int idx) in headerToIndex)
        //{
        //    Debug.Log("For headertype: " + head + " the index is: " + idx);
        //}

        //parse rows
        List<string> currentColumn = new List<string>();

        int remainingEntries = Mathf.Clamp(numPuzzles, 50, lines.Length) + currentLine;

        for (; currentLine < remainingEntries; currentLine++)
        {
            currentColumn.Clear();
            string line = lines[currentLine];
            current.Clear();
            inQuotes = false;
            //fill column
            for (int i = 0; i < line.Length; i++)
            {
                char c = line[i];
                if (c == '"') inQuotes = !inQuotes;//state flips
                else if (c == ',')//check if in quotes, else add string to headerColumns
                {
                    if (inQuotes)
                    {
                        current.Append(c);
                    }
                    else
                    {
                        currentColumn.Add(current.ToString());
                        current.Clear();
                    }
                }
                else current.Append(c);
            }
            currentColumn.Add(current.ToString());

            //create sudoku game out of column
            float difficulty;
            string initialGame;
            string completedGame;
            if (!convertData(currentColumn, headerToIndex, "difficulty", out difficulty)) continue;
            if (!getDataAsString(currentColumn, headerToIndex, "puzzle", out initialGame)) continue;
            if (!getDataAsString(currentColumn, headerToIndex, "solution", out completedGame)) continue;

            if(forceEasy)
            {
                if (difficulty > 0) continue;
            }

            SudokuGame game = new SudokuGame();
            game.difficulty = difficulty;
            game.initialBoard = initialGame;
            game.completedBoard = completedGame;
            games.Add(game);
        }

        Debug.Log("Saved: " + games.Count + " games.");

        //Save asset
        string outputPath = "Assets/GameData/" + name + ".asset";
        SudokuCatalogue catalogue = AssetDatabase.LoadAssetAtPath<SudokuCatalogue>(outputPath);

        if (catalogue == null)
        {
            catalogue = ScriptableObject.CreateInstance<SudokuCatalogue>();
            catalogue.games = games.ToArray();
            AssetDatabase.CreateAsset(catalogue, outputPath);
        }
        else
        {
            catalogue.games = games.ToArray();
            EditorUtility.SetDirty(catalogue);
        }

        Debug.Log("Saved catalogue!");
        AssetDatabase.SaveAssets();
        AssetDatabase.Refresh();
    }
    static bool getDataAsString(List<string> column, Dictionary<string, int> dict, string dictKey, out string data)
    {
        data = "";
        bool printErrors = false;
        if (!dict.TryGetValue(dictKey, out int columnNum))
        {
            if (printErrors) Debug.LogWarning($"Header key not found: {dictKey}");
            return false;
        }

        if (columnNum >= column.Count)
        {
            if (printErrors) Debug.LogWarning($"Column index out of range for {dictKey}. Needed {columnNum}, row only has {column.Count} columns.");
            return false;
        }

        data = column[columnNum].Trim();
        return true;
    }

    static bool convertData(List<string> column, Dictionary<string, int> dict, string dictKey, out float data)
    {
        data = 0;
        bool printErrors = false;
        if (!dict.TryGetValue(dictKey, out int columnNum))
        {
            if (printErrors) Debug.LogWarning($"Header key not found: {dictKey}");
            return false;
        }

        if (columnNum >= column.Count)
        {
            if (printErrors) Debug.LogWarning($"Column index out of range for {dictKey}. Needed {columnNum}, row only has {column.Count} columns.");
            return false;
        }

        string val = column[columnNum].Trim();

        if (!float.TryParse(val, NumberStyles.Float, CultureInfo.InvariantCulture, out data))
        {
            if (printErrors) Debug.LogWarning($"Could not parse {dictKey}. Raw value: [{val}] at column {columnNum}");
            return false;
        }

        return true;
    }
}