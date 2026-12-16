using System.Collections.Generic;
using TMPro;
using Unity.VisualScripting;
using UnityEngine;
using static UnityEngine.Rendering.DebugUI.Table;

public class CellManager : MonoBehaviour
{
    public GameObject cellPrefab;
    List<CellScript> cells;
    private const int GridSize = 9;
    public void CreateCells()
    {
        if (cells != null)
        {
            foreach (CellScript cell in cells) Destroy(cell.gameObject);
            cells.Clear();
        }
        else cells = new List<CellScript>();

        float normalizedCellSize = 1.0f / GridSize;

        Transform parent = this.transform;

        for (int i = 0; i < 81; i++)
        {
            GameObject newCell = Instantiate(cellPrefab, parent);
            newCell.name = "Cell_" + i.ToString();

            RectTransform rect = newCell.GetComponent<RectTransform>();

            int row = i / 9;
            int column = i % GridSize;

            float left = column * normalizedCellSize;
            float right = (column + 1) * normalizedCellSize;

            // Unity anchor Y = 0 is bottom.
            // Sudoku row 0 = top, so Y must be inverted.
            float top = 1.0f - row * normalizedCellSize;
            float bottom = 1.0f - (row + 1) * normalizedCellSize;

            rect.anchorMin = new Vector2(left, bottom);
            rect.anchorMax = new Vector2(right, top);

            // Stretch exactly between the anchors.
            rect.offsetMin = Vector2.zero;
            rect.offsetMax = Vector2.zero;

            rect.localScale = Vector3.one;
            rect.localRotation = Quaternion.identity;

            CellScript cs = newCell.GetComponent<CellScript>();
            cs.InitializeCell();
            cells.Add(cs);
        }
    }

    public void resetCells()
    {
        for(int i = 0; i < 9; i++)
        {
            for(int j = 0; j < 9; j++)
            {
                WriteToCell(i, j, -1);
            }
        }
    }
    public void WriteToCell(int x, int y, int number)
    {
        if (x < 0 || x >= GridSize || y < 0 || y >= GridSize)
        {
            Debug.LogError($"Cell coordinate ({x}, {y}) is outside the Sudoku board.");
            return;
        }

        int cellID = x + y * 9;

        if(cellID <= cells.Count)
        {
            CellScript cs = cells[cellID];
            cs.WriteCell(number);
        }
        else
        {
            Debug.LogError($"Empty cell at: {cellID}");
            return;
        }
    }
}
