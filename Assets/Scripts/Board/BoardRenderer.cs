using System;
using Unity.Mathematics;
using UnityEditor.U2D.Aseprite;
using UnityEngine;

public class BoardRenderer : MonoBehaviour
{
    private GraphicsBuffer cellBuffer;
    private Material boardMat;
    private cellFlagData[] cellFlags;
    private const string CellBufferKeyword = "_CELL_BUFFER_ON";
    private struct cellFlagData
    {
        public uint flags;
        public float time;
    }

    [Flags]
    public enum cellFlag : uint
    {
        None = 0,

        Correct = 1u << 0,
        Invalid = 1u << 1,
        Given = 1u << 2,
    }

    private void Awake()
    {
        // Creates a material instance belonging to this renderer.
        boardMat = this.gameObject.GetComponent<SpriteRenderer>().material;

        cellBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, 81, 8);

        if(cellFlags == null)
        {
            cellFlags = new cellFlagData[81];
            for (int i = 0; i < 81; i++) cellFlags[i] = new cellFlagData();
        }
        else
        {
            for (int i = 0; i < 81; i++) clearFlags(i / 9, i % 9);
        }

        setCellBuffer();
        deselect();
        boardMat.SetBuffer("cellFlags", cellBuffer);
        boardMat.EnableKeyword(CellBufferKeyword);
    }

    public void selectCell(int x, int y)
    {
        boardMat.SetInt("_SelectedCell", (x + y * 9));
    }

    public void deselect()
    {
        boardMat.SetInt("_SelectedCell", -1);
    }

    //adds specific flag on top of others
    public void addFlag(int x, int y, cellFlag flag)
    {
        if (!verifyCoords(x, y)) return;
        cellFlags[x + y * 9].flags |= (uint)flag;
        cellFlags[x + y * 9].time = Time.time;
        setCellBuffer();
    }

    //subtracts specific flag if it exists
    public void removeFlag(int x, int y, cellFlag flag)
    {
        if (!verifyCoords(x, y)) return;
        cellFlags[x + y * 9].flags &= (uint)flag ^ 0xFFu;//flips all bits
        cellFlags[x + y * 9].time = Time.time;
        setCellBuffer();
    }

    //overrides what was there before
    public void setFlag(int x, int y, cellFlag flag)
    {
        if (!verifyCoords(x, y)) return;
        cellFlags[x + y * 9].flags = (uint)flag;
        cellFlags[x + y * 9].time = 0;
        Debug.Log("Flag has been set!");
        setCellBuffer();
    }

    //clears all flags
    public void clearFlags(int x, int y)
    {
        if (!verifyCoords(x, y)) return;
        cellFlags[x + y * 9].flags = 0;
        cellFlags[x + y * 9].time = 0;
        setCellBuffer();
    }

    private bool verifyCoords(int x, int y)
    {
        if(x > 8 || y > 8 || x < 0 || y < 0)
        {
            Debug.LogError($"Invalid coords: ({x}, {y})!");
        }
        return true;
    }

    private void OnDestroy()
    {
        cellBuffer?.Dispose();
    }

    private void setCellBuffer()
    {
        cellBuffer.SetData(cellFlags);
    }
}
