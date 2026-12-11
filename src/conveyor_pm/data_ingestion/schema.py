from pathlib import Path
import yaml

"""
The schema module performs three functions:
- Loads sensor specifications from YAML.
- Standardizes inconsistent column names.
- Rejects datasets missing essential variables.
- This prevents silent errors when you add new controller exports
"""
def load_schema(config_path, schema_name):
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as file:
        schemas = yaml.safe_load(file)
    if schema_name not in schemas:
        raise ValueError(f"Unknown sensor schema: {schema_name}")
    return schemas[schema_name]


def standardize_columns(df, aliases):
    df = df.copy()
    df.columns = df.columns.str.strip()
    df = df.rename(columns=aliases)
    if df.columns.duplicated().any():
        duplicates = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(
            f"Duplicate standardized columns: {duplicates}")
    return df


def validate_required_columns(df, required_columns):

    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Required columns missing: {missing_columns}")
    return True