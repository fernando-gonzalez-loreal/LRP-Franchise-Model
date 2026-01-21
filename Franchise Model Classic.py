import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# =============================
# Config
# =============================
BASE_DIR = Path(__file__).resolve().parent

INPUT_XLSX = BASE_DIR / "LRP_Lasso_Input Split.xlsx"
INPUT_SHEET = 0

OUTPUT_XLSX = BASE_DIR / "LRP_Model_Output_Split.xlsx"

ID_COL = "Franchise"
WEEK_COL = "Week"
Y_COL = "Units"

# Variables allowed to have negative coefficients (two-column trick)
ALLOWED_NEGATIVES = {"Prophet_Predicted_Yhat", "Average_Price", "Promo"}

MAX_ITER = 20000

# =============================
# Manual Alpha Controls (YOU edit these)
# =============================
# Global default alpha if a Franchise not listed below
DEFAULT_ALPHA = 0.02

# Franchise-specific overrides (example)
# Put your exact franchise names as they appear in ID_COL
ALPHA_BY_ID = {
    # "Anthelios": 0.015,
    # "Toleriane": 0.020,
    # "Cicaplast": 0.012,
}

# Optional: if you want to run a sweep table to help pick alpha
RUN_ALPHA_SWEEP = True
ALPHA_GRID = np.logspace(-4, 0, 25)   # 1e-4 to 1.0, 25 points (edit if you want)
TARGET_NONZERO_MIN = 3
TARGET_NONZERO_MAX = 7


# =============================
# Helpers
# =============================
def _coerce_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def _drop_all_zero_predictors(df_x: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    sums = df_x.abs().sum(axis=0, skipna=True)
    keep_cols = sums[sums != 0].index.tolist()
    dropped = sums[sums == 0].index.tolist()
    return df_x[keep_cols], dropped


def _build_constrained_design(
    X: pd.DataFrame,
    allowed_negatives: set[str]
) -> tuple[np.ndarray, list[str], dict[str, tuple[int, int]]]:
    """
    Build a design matrix suitable for sklearn Lasso with positive=True.

    - For constrained vars: keep one column (coef >= 0)
    - For allowed-negative vars: create two columns x and -x (both coefs >= 0)
        effective coef = beta_pos - beta_neg
    """
    X = X.copy()

    design_cols = []
    design_names = []
    neg_pair_map = {}

    for col in X.columns:
        xcol = X[col].to_numpy(dtype=float)

        if col in allowed_negatives:
            pos_name = f"{col}__pos"
            neg_name = f"{col}__neg"
            design_cols.append(xcol)
            design_cols.append(-xcol)
            design_names.extend([pos_name, neg_name])
            neg_pair_map[col] = (len(design_names) - 2, len(design_names) - 1)
        else:
            design_cols.append(xcol)
            design_names.append(col)

    X_design = np.column_stack(design_cols) if design_cols else np.empty((len(X), 0))
    return X_design, design_names, neg_pair_map


def _recover_effective_coefs(
    coef_design: np.ndarray,
    design_names: list[str],
    neg_pair_map: dict[str, tuple[int, int]]
) -> pd.Series:
    """Convert design-space coefficients back to original variable coefficients."""
    effective = {}

    for name, val in zip(design_names, coef_design):
        if name.endswith("__pos") or name.endswith("__neg"):
            continue
        effective[name] = float(val)

    for orig, (i_pos, i_neg) in neg_pair_map.items():
        beta = float(coef_design[i_pos]) - float(coef_design[i_neg])
        effective[orig] = beta

    return pd.Series(effective).sort_values(key=lambda s: s.abs(), ascending=False)


def _fit_lasso_fixed_alpha(X_design: np.ndarray, y: np.ndarray, alpha: float) -> Pipeline:
    """
    Fixed alpha Lasso with scaling and positive constraint.
    """
    model = Pipeline(steps=[
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("lasso", Lasso(
            alpha=float(alpha),
            positive=True,
            max_iter=MAX_ITER
        ))
    ])
    model.fit(X_design, y)
    return model


def _alpha_sweep(_id: str, X_design: np.ndarray, y: np.ndarray, design_names: list[str], neg_pair_map: dict):
    """
    Evaluate a grid of alphas for one ID so you can pick a manual alpha.
    Returns a DataFrame.
    """
    rows = []
    for a in ALPHA_GRID:
        m = _fit_lasso_fixed_alpha(X_design, y, a)
        l = m.named_steps["lasso"]
        preds = m.predict(X_design)

        mse = mean_squared_error(y, preds)
        r2 = r2_score(y, preds) if np.var(y) > 0 else np.nan

        effective_coefs = _recover_effective_coefs(l.coef_.astype(float), design_names, neg_pair_map)
        n_nonzero = int((effective_coefs.abs() > 1e-12).sum())

        rows.append({
            "ID": str(_id),
            "alpha": float(a),
            "n_nonzero": n_nonzero,
            "MSE": float(mse),
            "R2": float(r2),
            "in_target_band": (TARGET_NONZERO_MIN <= n_nonzero <= TARGET_NONZERO_MAX)
        })
    out = pd.DataFrame(rows).sort_values(["ID", "alpha"])
    return out


# =============================
# Main
# =============================
def run_by_id(df: pd.DataFrame):
    contribution_rows = []
    diagnostics_rows = []
    sweep_rows = []

    ids = df[ID_COL].dropna().unique()

    for _id in ids:
        g = df.loc[df[ID_COL] == _id].copy()

        # Drop ID and Week
        drop_cols = [c for c in [ID_COL, WEEK_COL] if c in g.columns]
        g = g.drop(columns=drop_cols, errors="ignore")

        if Y_COL not in g.columns:
            raise KeyError(f"Missing target column '{Y_COL}' for ID={_id}")

        y = pd.to_numeric(g[Y_COL], errors="coerce").to_numpy(dtype=float)
        X = g.drop(columns=[Y_COL], errors="ignore")

        X = _coerce_numeric(X, X.columns.tolist())
        X, dropped_all_zero = _drop_all_zero_predictors(X)

        # Drop rows with NA in y
        valid = ~np.isnan(y)
        y = y[valid]
        X = X.loc[valid].copy()

        if X.shape[1] == 0 or len(y) == 0:
            diagnostics_rows.append({
                "ID": str(_id),
                "alpha_used": np.nan,
                "MSE": np.nan,
                "MAE": np.nan,
                "R2": np.nan,
                "Nonzero_Coefficients": 0,
                "Total_Predictors": int(X.shape[1]),
                "Dropped_AllZero_Predictors": ", ".join(dropped_all_zero) if dropped_all_zero else "",
                "Notes": "Skipped: no usable predictors or target"
            })
            continue

        # Fill NA predictors with 0
        X = X.fillna(0.0)

        # Build constrained design (positive + allowed negatives)
        X_design, design_names, neg_pair_map = _build_constrained_design(X, ALLOWED_NEGATIVES)

        # Optional sweep for this ID
        if RUN_ALPHA_SWEEP:
            sweep_rows.append(_alpha_sweep(str(_id), X_design, y, design_names, neg_pair_map))

        # Select alpha (manual)
        alpha_used = float(ALPHA_BY_ID.get(str(_id), DEFAULT_ALPHA))

        # Fit fixed-alpha model
        model = _fit_lasso_fixed_alpha(X_design, y, alpha_used)
        lasso = model.named_steps["lasso"]

        preds = model.predict(X_design)
        mse = mean_squared_error(y, preds)
        mae = mean_absolute_error(y, preds)
        r2 = r2_score(y, preds) if np.var(y) > 0 else np.nan

        effective_coefs = _recover_effective_coefs(lasso.coef_.astype(float), design_names, neg_pair_map)
        n_nonzero = int((effective_coefs.abs() > 1e-12).sum())
        p = int(X.shape[1])

        diagnostics_rows.append({
            "ID": str(_id),
            "alpha_used": alpha_used,
            "MSE": float(mse),
            "MAE": float(mae),
            "R2": float(r2),
            "Nonzero_Coefficients": n_nonzero,
            "Total_Predictors": p,
            "Dropped_AllZero_Predictors": ", ".join(dropped_all_zero) if dropped_all_zero else ""
        })

        # Contributions: coef * sum_x ; intercept * n_obs
        sums = X.sum(axis=0).to_dict()
        intercept = float(lasso.intercept_)
        n_obs = int(len(y))

        contribution_rows.append({
            "ID": str(_id),
            "term": "(Intercept)",
            "value": intercept,
            "sum_x": np.nan,
            "contribution": intercept * n_obs
        })

        for term, coef in effective_coefs.items():
            if abs(coef) <= 1e-12:
                continue
            sx = float(sums.get(term, 0.0))
            contribution_rows.append({
                "ID": str(_id),
                "term": term,
                "value": float(coef),
                "sum_x": sx,
                "contribution": float(coef) * sx
            })

    contributions = pd.DataFrame(contribution_rows)
    diagnostics = pd.DataFrame(diagnostics_rows)
    sweep = pd.concat(sweep_rows, ignore_index=True) if sweep_rows else pd.DataFrame()

    if not contributions.empty:
        contributions["percent_contribution"] = (
            contributions.groupby("ID")["contribution"]
            .transform(lambda s: s / np.nansum(s.values))
        )
        contributions = contributions.sort_values(["ID", "contribution"], ascending=[True, False])

    if not sweep.empty:
        sweep = sweep.sort_values(["ID", "alpha"])

    return contributions, diagnostics, sweep


def main():
    df = pd.read_excel(INPUT_XLSX, sheet_name=INPUT_SHEET)
    df.columns = df.columns.astype(str).str.strip()

    for c in [ID_COL, Y_COL]:
        if c not in df.columns:
            raise KeyError(f"Missing required column '{c}' in input file.")

    contributions, diagnostics, sweep = run_by_id(df)

    with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:
        contributions.to_excel(writer, sheet_name="Contributions", index=False)
        diagnostics.to_excel(writer, sheet_name="Diagnostics", index=False)
        if RUN_ALPHA_SWEEP:
            (sweep if not sweep.empty else pd.DataFrame({"note": ["No sweep output."]})
             ).to_excel(writer, sheet_name="Alpha_Sweep", index=False)

    print("✅ Fixed-alpha Lasso complete")
    print(f"   Output: {OUTPUT_XLSX}")
    print(f"   IDs modeled: {diagnostics.shape[0]}")
    if RUN_ALPHA_SWEEP:
        print(f"   Alpha sweep rows: {sweep.shape[0] if not sweep.empty else 0}")


if __name__ == "__main__":
    main()
