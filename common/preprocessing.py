"""Shared preprocessing, used by model training and by the API (decision #41).

Only named functions live here (never lambdas), so that scikit-learn / MLflow can
serialize them by reference.
"""

import pandas as pd

EDUCATION_OTHER = 4
UNDOCUMENTED_EDUCATION_VALUES = (0, 5, 6)


def clean_education(X: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of X where EDUCATION values 0, 5 and 6 are replaced by 4 ("other").

    Input and output are DataFrames, so the function can be wrapped in a scikit-learn
    FunctionTransformer later. The input DataFrame is never modified.
    """
    X = X.copy()
    undocumented = X["EDUCATION"].isin(UNDOCUMENTED_EDUCATION_VALUES)
    X["EDUCATION"] = X["EDUCATION"].mask(undocumented, EDUCATION_OTHER)
    return X
