using System;
using UnityEngine;

public class BoardInput : MonoBehaviour
{
    public event Action<Vector2Int> CellPressed;
    public event Action<int> NumberPressed;
    public event Action ClickedOutsideBoard;

    [SerializeField]
    private Camera targetCamera;
    private RectTransform cellRenderer;

    private const int GridSize = 9;

    private void Awake()
    {
        if (targetCamera == null)
        {
            targetCamera = Camera.main;
        }

        if (cellRenderer == null)
        {
            cellRenderer = GetComponent<RectTransform>();
        }
    }

    private void Update()
    {
        HandleMouseInput();
        HandleNumberInput();
    }

    private void TryPressCell(Vector2 screenPosition)
    {
        if (TryGetCell(screenPosition, out Vector2Int cell))
        {
            CellPressed?.Invoke(cell);
        }
    }

    public bool TryGetCell(Vector2 screenPosition, out Vector2Int cell)
    {
        cell = default;

        // Fire a ray from the camera
        Ray ray = targetCamera.ScreenPointToRay(screenPosition);

        Plane boardPlane = new Plane(cellRenderer.forward, cellRenderer.position);

        if (!boardPlane.Raycast(ray, out float distance))
        {
            return false;
        }

        Vector3 hitPositionWS = ray.GetPoint(distance);

        // This automatically accounts for the CellRenderer's
        // position, rotation, and scale.
        Vector3 hitPositionLS = cellRenderer.InverseTransformPoint(hitPositionWS);

        Rect boardRect = cellRenderer.rect;

        Vector2 hitPosition2D = new Vector2(hitPositionLS.x, hitPositionLS.y);

        // Click was on the board plane,
        // but outside the actual board rectangle
        if (!boardRect.Contains(hitPosition2D)) return false;

        // Convert local board position into normalized [0, 1]
        float normalizedX = Mathf.InverseLerp(boardRect.xMin, boardRect.xMax, hitPositionLS.x);
        float normalizedY = Mathf.InverseLerp(boardRect.yMin, boardRect.yMax, hitPositionLS.y);
        int column = Mathf.FloorToInt(normalizedX * GridSize);
        int row = Mathf.FloorToInt((1.0f - normalizedY) * GridSize);

        // Protect against clicking exactly on an outer edge
        column = Mathf.Clamp(column, 0, GridSize - 1);
        row = Mathf.Clamp(row, 0, GridSize - 1);
        cell = new Vector2Int(column, row);

        return true;
    }

    private void HandleNumberInput()
    {
        if (Input.GetKeyDown(KeyCode.Alpha1) ||
            Input.GetKeyDown(KeyCode.Keypad1))
        {
            NumberPressed?.Invoke(1);
        }
        else if (
            Input.GetKeyDown(KeyCode.Alpha2) ||
            Input.GetKeyDown(KeyCode.Keypad2))
        {
            NumberPressed?.Invoke(2);
        }
        else if (
            Input.GetKeyDown(KeyCode.Alpha3) ||
            Input.GetKeyDown(KeyCode.Keypad3))
        {
            NumberPressed?.Invoke(3);
        }
        else if (
            Input.GetKeyDown(KeyCode.Alpha4) ||
            Input.GetKeyDown(KeyCode.Keypad4))
        {
            NumberPressed?.Invoke(4);
        }
        else if (
            Input.GetKeyDown(KeyCode.Alpha5) ||
            Input.GetKeyDown(KeyCode.Keypad5))
        {
            NumberPressed?.Invoke(5);
        }
        else if (
            Input.GetKeyDown(KeyCode.Alpha6) ||
            Input.GetKeyDown(KeyCode.Keypad6))
        {
            NumberPressed?.Invoke(6);
        }
        else if (
            Input.GetKeyDown(KeyCode.Alpha7) ||
            Input.GetKeyDown(KeyCode.Keypad7))
        {
            NumberPressed?.Invoke(7);
        }
        else if (
            Input.GetKeyDown(KeyCode.Alpha8) ||
            Input.GetKeyDown(KeyCode.Keypad8))
        {
            NumberPressed?.Invoke(8);
        }
        else if (
            Input.GetKeyDown(KeyCode.Alpha9) ||
            Input.GetKeyDown(KeyCode.Keypad9))
        {
            NumberPressed?.Invoke(9);
        }
        else if (
           Input.GetKeyDown(KeyCode.Backspace) ||
           Input.GetKeyDown(KeyCode.Escape) ||
           Input.GetKeyDown(KeyCode.Delete))
        {
            NumberPressed?.Invoke(-1);
        }
    }

    private void HandleMouseInput()
    {
        if (!Input.GetMouseButtonDown(0))
        {
            return;
        }

        if (TryGetCell(Input.mousePosition, out Vector2Int cell))
        {
            CellPressed?.Invoke(cell);
        }
        else
        {
            ClickedOutsideBoard?.Invoke();
        }
    }
}