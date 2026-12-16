using UnityEngine;
using TMPro;

public class CellScript : MonoBehaviour
{
    private TMP_Text cellText;

    public void InitializeCell(string text = "")
    {
        cellText = GetComponent<TMP_Text>();
        cellText.enableAutoSizing = false;
        cellText.fontSize = 6.5f;

        cellText.alignment = TextAlignmentOptions.Center;
        cellText.text = text;
    }

    public void WriteCell(int number)
    {
        if (number == -1) cellText.text = "";
        else cellText.text = number.ToString();
    }
}
