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
    
    private int currentID;
    private float currentDifficulty;
    //private bool allowInput;//TODO

    [SerializeField]
    private BoardInput boardInput;
    private Vector2Int? selectedCell;
    private int[][] board;
    private int[][] completedBoard;

    private List<int> emptyCoords;
    private List<int> filledCoords;
    private List<int> givenCoords;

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

    public void RenderAlgorithmInput(int[][] algorithmBoard)
    {
        for (int x = 0; x < 9; x++)
        {
            for (int y = 0; y < 9; y++)
            {
                int number = algorithmBoard[x][y];

                bool isGiven = board[x][y] != -1;
                bool isCorrect = completedBoard[x][y] == number;
                boardRenderer.clearFlags(x, y);
                if (isGiven) boardRenderer.addFlag(x, y, BoardRenderer.cellFlag.Given);
                if (!isCorrect) boardRenderer.addFlag(x, y, BoardRenderer.cellFlag.Invalid);

                cellManager.WriteToCell(x, y, number);
            }
        }
    }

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
    public int[][] getCompletedBoard(int boardID)
    {
        return completedBoard;
    }

    public int[][] getStartingBoard(int boardID)
    {
        int maxSize = catalogue.games.Length;
        if (boardID >= maxSize)
        {
            Debug.LogError($"BoardID {boardID} too large!");
            boardID = boardID % maxSize;
        }
        if (board == null) initializeBoards();
        SudokuGame game = catalogue.games[boardID];
        prepareBoard(game.initialBoard, false);
        prepareBoard(game.completedBoard, true);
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

    private void LoadGame(int desiredID = -1, float difficulty = -1)
    {
        //for now
        currentID = desiredID == -1 && difficulty == -1 ? (int)Random.Range(0, catalogue.games.Length) : 0;

        //coord lists
        emptyCoords = new List<int>();
        filledCoords = new List<int>();
        givenCoords = new List<int>();

        initializeBoards();

        //now, grab gameID SudokuGame out of our catalogue
        //eventually replace with one that can also search for specific difficulty
        SudokuGame game = catalogue.games[currentID];
        prepareBoard(game.initialBoard, false);
        prepareBoard(game.completedBoard, true);
        currentDifficulty = game.difficulty;//nothing is done with this yet
    }

    private void prepareBoard(string stringBoard, bool isCompletedBoard)
    {
        for(int currentCoord = 0; currentCoord < 81; currentCoord++)
        {
            char charAtCoord = stringBoard.ElementAt(currentCoord);
            int valueAtCoord = charAtCoord == '.' ? -1 : charAtCoord - '0';
            Vector2Int cell = new Vector2Int(currentCoord % 9, currentCoord / 9);
            if (!isCompletedBoard)
            {
                if (valueAtCoord > 0) givenCoords.Add(currentCoord);
                else emptyCoords.Add(currentCoord);
                setValueAtCoord(cell.x, cell.y, valueAtCoord);
                cellManager.WriteToCell(cell.x, cell.y, valueAtCoord);
            }
            else setCompletedValueAtCoord(cell.x, cell.y, valueAtCoord);
        }
    }

    private void initializeBoards()
    {
        board = new int[9][];
        for (int i = 0; i < 9; i++)
        {
            board[i] = new int[9];
            for (int j = 0; j < 9; j++)
            {
                board[i][j] = -1;
            }
        }
        completedBoard = new int[9][];
        for (int i = 0; i < 9; i++)
        {
            completedBoard[i] = new int[9];
            for (int j = 0; j < 9; j++)
            {
                completedBoard[i][j] = -1;
            }
        }
    }


    #endregion
}
