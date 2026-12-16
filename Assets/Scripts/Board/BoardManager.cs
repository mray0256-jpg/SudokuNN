using UnityEngine;
using System.Collections.Generic;
using System.Linq;
using Unity.VisualScripting;

public class BoardManager : MonoBehaviour
{
    public CellManager cellManager;
    public BoardRenderer boardRenderer;
    public SudokuCatalogue catalogue;

    //game settings
    public bool debugBoardMode;
    public bool displayCorrectTiles;
    public bool displayIncorrectTiles;
    public bool allowIllegalTiles;

    public bool auto = false;
    public bool renderInput;
    
    private int currentID;

    [SerializeField]
    private BoardInput boardInput;
    private Vector2Int? selectedCell;
    private int[][] board;
    private int[][] completedBoard;

    void Start()
    {
        cellManager.CreateCells();
        LoadGame();
    }

    private void OnValidate()
    {
        if(auto == true)
        {
            auto = false;
            autoComplete();
        }
    }
    private void OnEnable()
    {
        boardInput.CellPressed += HandleCellPressed;
        boardInput.NumberPressed += HandleNumberPressed;
        boardInput.ClickedOutsideBoard += DeselectCell;
    }

    private void OnDisable()
    {
        boardInput.CellPressed -= HandleCellPressed;
        boardInput.NumberPressed -= HandleNumberPressed;
        boardInput.ClickedOutsideBoard -= DeselectCell;
    }

    #region gameState

    private void resetGame()
    {
        cellManager.resetCells();
        LoadGame(currentID);
    }

    private void autoComplete()
    {
        //allowInput = false;
        for(int x = 0; x < 9; x++)
        {
            for(int y = 0; y < 9; y++)
            {
                int number = getCompletedValueAtCoord(x, y);
                cellManager.WriteToCell(x, y, number);
                bool isGiven = board[x][y] != -1;
                boardRenderer.clearFlags(x, y);
                if(isGiven) boardRenderer.setFlag(x, y, BoardRenderer.cellFlag.Given);
                else boardRenderer.setFlag(x, y, BoardRenderer.cellFlag.None);
            }
        }
    }
    private void newGame()
    {
        cellManager.resetCells();
        LoadGame();
    }

    #endregion

    #region algorithmInput
    public bool RenderSingleInput(int xIdx, int yIdx, int digit)
    {
        //bool isGiven = board[xIdx][yIdx] != -1;
        bool isCorrect = completedBoard[xIdx][yIdx] == digit;
        boardRenderer.clearFlags(xIdx, yIdx);
        if (isCorrect) boardRenderer.addFlag(xIdx, yIdx, BoardRenderer.cellFlag.Correct);
        //else if (isGiven) boardRenderer.addFlag(xIdx, yIdx, BoardRenderer.cellFlag.Given);
        else if (!isCorrect) boardRenderer.addFlag(xIdx, yIdx, BoardRenderer.cellFlag.Invalid);

        cellManager.WriteToCell(xIdx, yIdx, digit);
        return isCorrect;
    }

    #endregion

    #region userInput

    private void HandleCellPressed(Vector2Int cell)
    {
        if(debugBoardMode) Debug.Log($"Clicked cell ({cell.x}, {cell.y})");
        SelectCell(cell.x, cell.y);
    }

    private void SelectCell(int x, int y)
    {
        selectedCell = new Vector2Int(x, y);
        boardRenderer.selectCell(x, y);
    }

    private void HandleNumberPressed(int number)
    {
        // Ignore number input when nothing is selected.
        if (!selectedCell.HasValue) return;

        Vector2Int cell = selectedCell.Value;

        //actual logic
        if (!modifyBoard(cell.x, cell.y, number, out int flags)) return;

        //rendering
        if (debugBoardMode) Debug.Log($"Writing {number} to ({cell.x}, {cell.y})");

        cellManager.WriteToCell(cell.x, cell.y, number);
        if (number == -1)//delete cell
        {
            boardRenderer.clearFlags(cell.x, cell.y);
        }
        else
        {
            boardRenderer.setFlag(cell.x, cell.y, BoardRenderer.cellFlag.Correct);
        }
        DeselectCell();
    }


    private void DeselectCell()
    {
        if (!selectedCell.HasValue) return;
        selectedCell = null;
        boardRenderer.deselect();
    }
    #endregion

    #region boardLogic
    private int getValueAtCoord(int x, int y)
    {
        return board[x][y];
    }

    private void setValueAtCoord(int x, int y, int value)
    {
        board[x][y] = value;
    }

    private int getCompletedValueAtCoord(int x, int y)
    {
        return completedBoard[x][y];
    }

    private void setCompletedValueAtCoord(int x, int y, int value)
    {
        completedBoard[x][y] = value;
    }

    private bool modifyBoard(int x, int y, int newValue, out int flags)
    {
        flags = 0;
        if (!allowIllegalTiles && !checkValidity(x, y, newValue))
        {
            if (debugBoardMode) Debug.Log("Illegal move!");
            return false;
        }

        //move is allowed, set correct flags
        setValueAtCoord(x, y, newValue);
        flags = 1;

        return true;
    }

    //checks the box, row, and columnt to find repeats
    //assumes box isn't given
    private bool checkValidity(int x, int y, int newValue)
    {
        if (newValue == -1) return true;

        int[] surroundingValues = getSurroundingSquareValues(x, y);
        for(int i = 0; i < 9; i++)
        {
            if (surroundingValues[i] == newValue) return false;
        }
        for (int i = 0; i < 9; i++)
        {
            if (i != x && getValueAtCoord(i, y) == newValue) return false;
        }
        for (int i = 0; i < 9; i++)
        {
            if (i != y && getValueAtCoord(x, i) == newValue) return false;
        }

        return true;
    }

    private int[] getSurroundingSquareValues(int x, int y)
    {
        int[] square = new int[9];

        //finds which 3x3 x,y belong to and returns values
        int horz = (x / 3) * 3;
        int vert = (y / 3) * 3;

        for(int i = 0; i < 3; i++)
        {
            square[i * 3] = getValueAtCoord(horz, vert + i);
            square[i * 3 + 1] = getValueAtCoord(horz + 1, vert + i);
            square[i * 3 + 2] = getValueAtCoord(horz + 2, vert + i);
        }
        return square;
    }

    #endregion

    #region loading
    private readonly int[][] trainingBoard = CreateGrid();
    private readonly int[][] trainingSolution = CreateGrid();
    public void ReadTrainingPuzzle(int id,
        out int[][] puzzle, out int[][] solution)
    {
        puzzle = trainingBoard;
        solution = trainingSolution;

        ReadPuzzle(id, puzzle, solution);
    }

    public int[][] getStartingBoard(int boardID)
    {
        board ??= CreateGrid();
        completedBoard ??= CreateGrid();

        ReadPuzzle(boardID, board, completedBoard);

        for (int y = 0; y < 9; y++)
        {
            for (int x = 0; x < 9; x++)
            {
                cellManager.WriteToCell(x, y, board[x][y]);
            }
        }

        return board;
    }

    public float getDifficulty(int boardID)
    {
        SudokuGame game = catalogue.games[boardID];
        if(debugBoardMode) Debug.Log($"Difficulty: {game.difficulty}");
        return game.difficulty;
    }

    public void clearAllFlags()
    {
        for(int x = 0; x < 9; x++)
        {
            for(int y = 0; y < 9; y++)
            {
                boardRenderer.clearFlags(x, y);
            }
        }
    }

    private void LoadGame(int desiredID = -1)
    {
        currentID = desiredID < 0
            ? Random.Range(0, catalogue.games.Length)
            : desiredID;

        getStartingBoard(currentID);
    }

    private static int[][] CreateGrid()
    {
        var grid = new int[9][];

        for (int x = 0; x < 9; x++)
            grid[x] = new int[9];

        return grid;
    }

    private void ReadPuzzle(int id, int[][] puzzle, int[][] solution)
    {
        SudokuGame game = catalogue.games[id];

        for (int i = 0; i < 81; i++)
        {
            int x = i % 9;
            int y = i / 9;

            char digit = game.initialBoard[i];

            puzzle[x][y] = digit == '.' ? -1 : digit - '0';
            solution[x][y] = game.completedBoard[i] - '0';
        }
    }


    #endregion
}
