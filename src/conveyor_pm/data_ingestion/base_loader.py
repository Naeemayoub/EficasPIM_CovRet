from abc import ABC, abstractmethod

import pandas as pd


class BaseLoader(ABC):
    """
    Abstract interface for offline data loaders.
    """

    @abstractmethod
    def load(self) -> pd.DataFrame:
        """
        Load data and return a pandas DataFrame.
        """
        raise NotImplementedError