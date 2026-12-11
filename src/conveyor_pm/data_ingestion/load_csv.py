from pathlib import Path

import pandas as pd

from .base_loader import BaseLoader


class CSVLoader(BaseLoader):

    def __init__(self, file_path, separator=",", encoding="utf-8-sig", decimal="."):
        self.file_path = Path(file_path)
        self.separator = separator
        self.encoding = encoding
        self.decimal = decimal

    def load(self) -> pd.DataFrame:

        if not self.file_path.exists():
            raise FileNotFoundError(f"CSV file not found: {self.file_path}")
        df = pd.read_csv(self.file_path, sep=self.separator, encoding=self.encoding, decimal=self.decimal, low_memory=False)
        df.columns = df.columns.str.strip()
        return df