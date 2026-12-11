import pandas as pd

from sqlalchemy import create_engine, text

from .base_loader import BaseLoader


class SQLLoader(BaseLoader):

    def __init__(
        self,
        connection_string,
        query,
        parameters=None
    ):

        self.connection_string = connection_string
        self.query = query
        self.parameters = parameters or {}

    def load(self) -> pd.DataFrame:

        engine = create_engine(
            self.connection_string
        )

        try:

            with engine.connect() as connection:

                df = pd.read_sql_query(
                    text(self.query),
                    connection,
                    params=self.parameters
                )

            return df

        finally:

            engine.dispose()