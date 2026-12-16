using System.Collections.Generic;
using UnityEngine;
using Unity.Mathematics;
using System.Numerics;

public class AlgorithmBasic : MonoBehaviour
{
    private uint[] cellMasks;
    private uint[] rowMasks;
    private uint[] colMasks;
    private uint[] boxMasks;



    const uint ALL = 0x1FFu;

    public void initializeGame(int[][] board)
    {
        cellMasks = new uint[81];
        rowMasks = new uint[9];
        boxMasks = new uint[9];
        colMasks = new uint[9];

        for (int x = 0; x < 9; x++)
        {
            for (int y = 0; y < 9; y++)
            {
                int input = board[x][y];
                if (input == -1) continue;
                uint bit = 0u >> input;
                cellMasks[x + y * 9] = 0x00;
                rowMasks[x] |= bit;
                colMasks[y] |= bit;
                boxMasks[x / 3 + y / 3] |= bit;
            }
        }
        //generate candidates
        int bestCell = 0;
        int bestCount = 10;
        for (int x = 0; x < 9; x++)
        {
            for (int y = 0; y < 9; y++)
            {
                uint bit = ALL & ~(rowMasks[x] | colMasks[y] | boxMasks[x / 3 + y / 3]);
                cellMasks[x + y * 9] = bit;
                int count = math.countbits(bit);
                if (count < bestCount && count > 1)
                {
                    bestCell = x + y * 9;
                }
                //if(count)
            }
        }
    }
    public float[] determineCandidates(int[][] board)
    {
        const uint AllDigits = 0x1FFu;

        uint[] cellMasks = new uint[81];
        uint[] rowMasks = new uint[9];
        uint[] columnMasks = new uint[9];
        uint[] boxMasks = new uint[9];

        //intialize bitmasks
        for (int row = 0; row < 9; row++)
        {
            for (int column = 0; column < 9; column++)
            {
                int value = board[row][column];

                if (value == -1) continue;

                int digitIndex = value - 1;

                uint digitBit = 1u << digitIndex;

                int box = (row / 3) * 3 + column / 3;

                rowMasks[row] |= digitBit;
                columnMasks[column] |= digitBit;
                boxMasks[box] |= digitBit;
            }
        }
        //generate cell masks
        for (int row = 0; row < 9; row++)
        {
            for (int column = 0; column < 9; column++)
            {
                int cell = row * 9 + column;
                int value = board[row][column];

                if (value != -1)
                {
                    int digitIndex = value - 1;
                    cellMasks[cell] = 1u << digitIndex;
                }
                else
                {
                    int box = (row / 3) * 3 + column / 3;
                    uint unavailable = rowMasks[row] | columnMasks[column] | boxMasks[box];

                    cellMasks[cell] = AllDigits & ~unavailable;
                }
            }
        }
        float[] candidates =new float[729];
        //fill candidates
        for (int cell = 0; cell < 81; cell++)
        {
            for (int digit = 0; digit < 9; digit++)
            {
                uint digitBit =  1u << digit;

                candidates[ cell * 9 + digit ] = (cellMasks[cell] & digitBit) != 0u ? 1.0f : 0.0f;
            }
        }
        return candidates;
    }

    public float[] determinePeers(int[][] board, int xIdx, int yIdx)
    {
        float[] peers = new float[180];
        int peerIdx = 0;
        //record row
        for(int row = 0; row < 9; row++)
        {
            if (row == xIdx) continue;

            int value = board[row][yIdx];
            if(value > 0)
            {
                peers[peerIdx * 9 + value - 1] = 1;
            }
            //else the slot remains 0x9

            peerIdx++;
        }

        //record col
        for (int col = 0; col < 9; col++)
        {
            if (col == yIdx) continue;

            int value = board[xIdx][col];
            if (value > 0)
            {
                peers[peerIdx * 9 + value - 1] = 1;
            }
            //else the slot remains 0x9

            peerIdx++;
        }

        //record box
        for (int box = 0; box < 9; box++)
        {
            int row = (xIdx / 3) * 3 + box / 3;
            int col = (yIdx / 3) * 3 + box % 3;

            if (col == yIdx || row == xIdx) continue;

            int value = board[row][col];
            if (value > 0)
            {
                peers[peerIdx * 9 + value - 1] = 1;
            }
            //else the slot remains 0x9

            peerIdx++;
        }

        if (peerIdx != 20) Debug.Log("Peer index issue! Is: " + peerIdx);
        return peers;
    }

    //no new allocations
    public void recordPeers(int[][] board, int xIdx, int yIdx, List<float> inputs)
    {
        int firstIndex = inputs.Count;
        for (int i = 0; i < 180; i++) inputs.Add(0);

        int peerIdx = 0;
        //record row
        for (int row = 0; row < 9; row++)
        {
            if (row == xIdx) continue;

            int value = board[row][yIdx];
            if (value > 0)
            {
                inputs[firstIndex + peerIdx * 9 + value - 1] = 1;
            }

            peerIdx++;
        }

        //record col
        for (int col = 0; col < 9; col++)
        {
            if (col == yIdx) continue;

            int value = board[xIdx][col];
            if (value > 0)
            {
                inputs[firstIndex + peerIdx * 9 + value - 1] = 1;
            }

            peerIdx++;
        }

        //record box
        for (int box = 0; box < 9; box++)
        {
            int row = (xIdx / 3) * 3 + box / 3;
            int col = (yIdx / 3) * 3 + box % 3;

            if (col == yIdx || row == xIdx) continue;

            int value = board[row][col];
            if (value > 0)
            {
                inputs[firstIndex + peerIdx * 9 + value - 1] = 1;
            }

            peerIdx++;
        }

        if (peerIdx != 20) Debug.Log("Peer index issue! Is: " + peerIdx);
    }
}
