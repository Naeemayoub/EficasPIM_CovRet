from pathlib import Path

import pandas as pd

from .base_loader import BaseLoader


class ExcelLoader(BaseLoader):

    def __init__(self, file_path, sheet_name=0):
        self.file_path = Path(file_path)
        self.sheet_name = sheet_name

    def load(self) -> pd.DataFrame:

        if not self.file_path.exists():
            raise FileNotFoundError(f"Excel file not found: {self.file_path}")

        df = pd.read_excel(self.file_path, sheet_name=self.sheet_name, engine="openpyxl")
        df.columns = df.columns.str.strip()
        return df