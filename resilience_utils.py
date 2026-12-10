"""Cleaning and cohort definitions shared by the TIMSS notebooks."""

import numpy as np
import pandas as pd


def require_columns(frame, columns):
    """Fail early with the names of columns missing from an input CSV."""
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def recode_missing(frame, missing_codes_by_column=None):
    """Return a cleaned copy, using only explicitly configured missing codes.

    Blank strings become NaN. Numeric codes vary by variable: for example, 9
    can be a valid scale value, so it must not be replaced across every column.
    Supply a mapping such as {column: [codes confirmed by the data codebook]}.
    """
    cleaned = frame.replace(r"^\s*$", np.nan, regex=True)
    for column, codes in (missing_codes_by_column or {}).items():
        require_columns(cleaned, [column])
        numeric_and_text_codes = list(codes) + [str(code) for code in codes]
        cleaned[column] = cleaned[column].replace(numeric_and_text_codes, np.nan)
    return cleaned


def define_resilience(frame, ses_col="BSBGHER", score_col="BSSSCI01", share=0.25):
    """Label the lowest-SES fraction of ONE country's observed students.

    Exclude students missing SES or science achievement; these quantities define
    the outcome and are never imputed. Keep floor(n * share) low-SES students,
    resolving SES ties in input order. The science threshold is the score of the
    floor(n * share)-th highest-scoring student. Include all science ties at that
    threshold. Preserve row indices and input order for matching to raw records.
    """
    require_columns(frame, [ses_col, score_col])
    if not frame.index.is_unique:
        raise ValueError("Student row indices must be unique before labeling")
    if not 0 < share < 1:
        raise ValueError("share must be strictly between 0 and 1")
    observed = frame.dropna(subset=[ses_col, score_col]).copy()
    observed[[ses_col, score_col]] = observed[[ses_col, score_col]].apply(
        pd.to_numeric, errors="raise",
    )
    count = int(len(observed) * share)
    if count < 1:
        raise ValueError("Not enough observed students for the requested share")

    science_threshold = observed[score_col].nlargest(count).min()
    selected_indices = observed[ses_col].sort_values(kind="mergesort").index[:count]
    low_ses = observed.loc[observed.index.isin(selected_indices)].copy()
    low_ses["resilience"] = (low_ses[score_col] >= science_threshold).astype(int)
    return low_ses


def label_countries(students, country_col="IDCNTRY", share=0.25):
    """Apply the same resilience definition separately within each country."""
    require_columns(students, [country_col])
    if students.empty or students[country_col].isna().any():
        raise ValueError("Select students with known country codes before labeling")
    return pd.concat([
        define_resilience(country, share=share)
        for _, country in students.groupby(country_col, sort=True)
    ])


def predictor_columns(students, first="BTBS14", last="ITSEX"):
    """Recover the original contiguous predictor block, excluding target leakage.

    The historical CSV schema stores predictors from BTBS14 through ITSEX.
    Inspect this returned list when using a differently ordered export.
    """
    require_columns(students, [first, last])
    columns = students.loc[:, first:last].columns.tolist()
    if not columns or any(
        column in {"resilience", "IDCNTRY"} or column.startswith("BSSSCI")
        for column in columns
    ):
        raise ValueError("Check the CSV column order; predictor block is invalid")
    return columns
