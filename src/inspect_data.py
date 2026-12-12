from pathlib import Path
import openpyxl
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

for xlsx in sorted(DATA_DIR.glob("*.xlsx")):
    print("=" * 80)
    print("FILE:", xlsx.name)
    wb = openpyxl.load_workbook(xlsx, data_only=False)
    print("Sheets:", wb.sheetnames)
    for sheet in wb.sheetnames:
        ws = wb[sheet]
        print(f"\n--- Sheet: {sheet} (rows={ws.max_row}, cols={ws.max_column}) ---")
        if ws.max_row <= 60:
            for r in range(1, ws.max_row + 1):
                vals = [ws.cell(r, c).value for c in range(1, ws.max_column + 1)]
                if any(v is not None for v in vals):
                    print(f"Row {r}: {vals}")
        else:
            df = pd.read_excel(xlsx, sheet_name=sheet)
            print("Shape:", df.shape)
            print("Columns:", df.columns.tolist())
            print("Dtypes:\n", df.dtypes)
            print("Nulls:\n", df.isnull().sum())
            print("Duplicates:", df.duplicated().sum())
            print("Head:\n", df.head(5))
            print("Describe:\n", df.describe(include="all"))
