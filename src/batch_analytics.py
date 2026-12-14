"""Pure data-filtering, search, pagination, and summary helpers for Batch Analytics."""

from typing import Any, Dict, Optional, Sequence, Tuple
import pandas as pd

from src.schema import ID_COLUMN


def filter_dataframe_by_search(df: pd.DataFrame, search_query: str) -> pd.DataFrame:
    """Filter rows case-insensitively across any matching text or numeric column."""
    if df is None or df.empty:
        return df

    query = (search_query or "").strip().lower()
    if not query:
        return df

    mask = pd.Series(False, index=df.index)
    for col in df.columns:
        col_text = df[col].astype(str).str.lower()
        mask = mask | col_text.str.contains(query, regex=False, na=False)
    return df.loc[mask].copy()


def filter_batch_results(
    df: pd.DataFrame,
    contracts: Optional[Sequence[str]] = None,
    internet_services: Optional[Sequence[str]] = None,
    payment_methods: Optional[Sequence[str]] = None,
    tenure_range: Optional[Tuple[int, int]] = None,
    monthly_charges_range: Optional[Tuple[float, float]] = None,
    risk_categories: Optional[Sequence[str]] = None,
    search_query: str = "",
) -> pd.DataFrame:
    """Apply business and risk filters to scored batch prediction results."""
    if df is None or df.empty:
        return pd.DataFrame(columns=df.columns if df is not None else [])

    filtered = df.copy()

    if contracts is not None and "Contract" in filtered.columns:
        filtered = filtered[filtered["Contract"].isin(list(contracts))]
    if internet_services is not None and "InternetService" in filtered.columns:
        filtered = filtered[filtered["InternetService"].isin(list(internet_services))]
    if payment_methods is not None and "PaymentMethod" in filtered.columns:
        filtered = filtered[filtered["PaymentMethod"].isin(list(payment_methods))]
    if tenure_range is not None and "tenure" in filtered.columns:
        low_t, high_t = tenure_range
        filtered = filtered[(filtered["tenure"] >= low_t) & (filtered["tenure"] <= high_t)]
    if monthly_charges_range is not None and "MonthlyCharges" in filtered.columns:
        low_m, high_m = monthly_charges_range
        filtered = filtered[
            (filtered["MonthlyCharges"] >= low_m) & (filtered["MonthlyCharges"] <= high_m)
        ]
    if risk_categories is not None and "Risk_Category" in filtered.columns:
        filtered = filtered[filtered["Risk_Category"].isin(list(risk_categories))]

    return filter_dataframe_by_search(filtered, search_query).reset_index(drop=True)


def paginate_dataframe(
    df: pd.DataFrame,
    page: int = 1,
    page_size: int = 25,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Slice a DataFrame into a single page and return pagination metadata."""
    if page_size <= 0:
        raise ValueError("page_size must be a positive integer.")

    total_rows = len(df)
    if total_rows == 0:
        return df.copy(), {
            "page": 1,
            "total_pages": 1,
            "total_rows": 0,
            "start_row": 0,
            "end_row": 0,
        }

    total_pages = max(1, (total_rows + page_size - 1) // page_size)
    current_page = min(max(1, int(page)), total_pages)
    start_idx = (current_page - 1) * page_size
    end_idx = min(start_idx + page_size, total_rows)

    return df.iloc[start_idx:end_idx].copy(), {
        "page": current_page,
        "total_pages": total_pages,
        "total_rows": total_rows,
        "start_row": start_idx + 1,
        "end_row": end_idx,
    }


def compute_batch_summary_metrics(results_df: pd.DataFrame) -> Dict[str, Any]:
    """Compute prediction summary KPIs directly from scored batch outputs."""
    if results_df is None or results_df.empty:
        return {
            "total_customers": 0,
            "predicted_churn": 0,
            "predicted_retained": 0,
            "avg_churn_probability": 0.0,
            "high_risk_customers": 0,
            "medium_risk_customers": 0,
            "low_risk_customers": 0,
        }

    total = len(results_df)
    churn_count = int((results_df["Predicted_Churn"] == "Yes").sum())
    retained_count = int((results_df["Predicted_Churn"] == "No").sum())
    avg_prob = float(results_df["Churn_Probability"].mean())
    high_risk = int((results_df["Risk_Category"] == "High Risk").sum())
    med_risk = int((results_df["Risk_Category"] == "Medium Risk").sum())
    low_risk = int((results_df["Risk_Category"] == "Low Risk").sum())

    return {
        "total_customers": total,
        "predicted_churn": churn_count,
        "predicted_retained": retained_count,
        "avg_churn_probability": avg_prob,
        "high_risk_customers": high_risk,
        "medium_risk_customers": med_risk,
        "low_risk_customers": low_risk,
    }


def build_prediction_display_table(results_df: pd.DataFrame) -> pd.DataFrame:
    """Select and format key business + prediction columns for the Batch Results table."""
    ordered_cols = []
    if ID_COLUMN in results_df.columns:
        ordered_cols.append(ID_COLUMN)
    for col in [
        "Contract",
        "tenure",
        "MonthlyCharges",
        "Predicted_Churn",
        "Churn_Probability",
        "Risk_Category",
    ]:
        if col in results_df.columns:
            ordered_cols.append(col)

    display_df = results_df[ordered_cols].copy()
    if "Risk_Category" in display_df.columns:
        risk_badges = {
            "High Risk": "● High Risk",
            "Medium Risk": "● Medium Risk",
            "Low Risk": "● Low Risk",
        }
        display_df["Risk_Category"] = display_df["Risk_Category"].map(
            lambda v: risk_badges.get(str(v), str(v))
        )
    return display_df
