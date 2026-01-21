import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# =============================
# Config
# =============================
BASE_DIR = Path(__file__).resolve().parent

INPUT_XLSX = BASE_DIR / "LRP_Lasso_Input Split.xlsx"
INPUT_SHEET = 0

OUTPUT_XLSX = BASE_DIR / "LRP_Model_Output_Lasso_vs_Ridge.xlsx"

ID_COL = "Franchise"
WEEK_COL = "Week"
Y_COL = "Units"

# Variables allowed to have negative coefficients (two-column trick)
ALLOWED_NEGATIVES = {"Prophet_Predicted_Yhat", "Average_Price", "Promo"}

MAX_ITER = 20000

# Global shrinkage controls
LASSO_ALPHA = 0.02   # higher => fewer variables; lower => more variables
RIDGE_ALPHA = 1.0    # higher => more shrinkage; lower => closer to OLS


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
    Design expansion:
      - For allowed-negative vars: add x and -x
      - Effective beta = beta_pos - beta_neg
    """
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
    effective = {}

    for name, val in zip(design_names, coef_design):
        if name.endswith("__pos") or name.endswith("__neg"):
            continue
        effective[name] = float(val)

    for orig, (i_pos, i_neg) in neg_pair_map.items():
        effective[orig] = float(coef_design[i_pos]) - float(coef_design[i_neg])

    return pd.Series(effective).sort_values(key=lambda s: s.abs(), ascending=False)


def _fit_lasso(X_design: np.ndarray, y: np.ndarray) -> Pipeline:
    return Pipeline(steps=[
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("model", Lasso(alpha=float(LASSO_ALPHA), positive=True, max_iter=MAX_ITER))
    ]).fit(X_design, y)


def _fit_ridge(X_design: np.ndarray, y: np.ndarray) -> Pipeline:
    return Pipeline(steps=[
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("model", Ridge(alpha=float(RIDGE_ALPHA), fit_intercept=True))
    ]).fit(X_design, y)


def _lasso_contrib_table(_id: str, intercept: float, effective_coefs: pd.Series, x_sum: dict, n_obs: int) -> pd.DataFrame:
    # Lasso: keep only nonzero terms
    rows = [{
        "ID": str(_id),
        "term": "(Intercept)",
        "value": float(intercept),
        "sum_x": np.nan,
        "contribution": float(intercept) * int(n_obs)
    }]

    for term, coef in effective_coefs.items():
        if abs(float(coef)) <= 1e-12:
            continue
        sx = float(x_sum.get(term, 0.0))
        rows.append({
            "ID": str(_id),
            "term": term,
            "value": float(coef),
            "sum_x": sx,
            "contribution": float(coef) * sx
        })

    out = pd.DataFrame(rows)
    out["percent_contribution"] = out.groupby("ID")["contribution"].transform(lambda s: s / np.nansum(s.values))
    return out.sort_values(["ID", "contribution"], ascending=[True, False])


def _ridge_directionality_table(_id: str, effective_coefs: pd.Series, X: pd.DataFrame) -> pd.DataFrame:
    """
    Ridge directionality (safer than % contribution):
    - coef: effective beta
    - x_std: standard deviation of X (within franchise)
    - signal_strength: |beta| * x_std  (rankable)
    """
    x_std = X.std(axis=0, ddof=0).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    rows = []
    for term, beta in effective_coefs.items():
        rows.append({
            "ID": str(_id),
            "term": term,
            "coef": float(beta),
            "x_std": float(x_std.get(term, 0.0)),
            "signal_strength": float(abs(beta)) * float(x_std.get(term, 0.0))
        })

    out = pd.DataFrame(rows)
    out = out.sort_values(["ID", "signal_strength"], ascending=[True, False])
    return out


# =============================
# Main
# =============================
def run(df: pd.DataFrame):
    lasso_contrib_frames = []
    lasso_diag_rows = []

    ridge_contrib_frames = []
    ridge_diag_rows = []
    ridge_dir_frames = []

    ids = df[ID_COL].dropna().unique()

    for _id in ids:
        g = df.loc[df[ID_COL] == _id].copy()

        # Remove ID/week from modeling frame
        g = g.drop(columns=[c for c in [ID_COL, WEEK_COL] if c in g.columns], errors="ignore")

        if Y_COL not in g.columns:
            raise KeyError(f"Missing target column '{Y_COL}' for ID={_id}")

        y = pd.to_numeric(g[Y_COL], errors="coerce").to_numpy(dtype=float)
        X = g.drop(columns=[Y_COL], errors="ignore")

        X = _coerce_numeric(X, X.columns.tolist())
        X, dropped_all_zero = _drop_all_zero_predictors(X)

        valid = ~np.isnan(y)
        y = y[valid]
        X = X.loc[valid].copy()

        if X.shape[1] == 0 or len(y) == 0:
            lasso_diag_rows.append({"ID": str(_id), "Notes": "Skipped"})
            ridge_diag_rows.append({"ID": str(_id), "Notes": "Skipped"})
            continue

        X = X.fillna(0.0)

        X_design, design_names, neg_pair_map = _build_constrained_design(X, ALLOWED_NEGATIVES)

        x_sum = X.sum(axis=0).to_dict()
        n_obs = int(len(y))
        p = int(X.shape[1])

        # -------------------------
        # LASSO
        # -------------------------
        lasso_pipe = _fit_lasso(X_design, y)
        lasso = lasso_pipe.named_steps["model"]

        lasso_preds = lasso_pipe.predict(X_design)
        lasso_mse = mean_squared_error(y, lasso_preds)
        lasso_mae = mean_absolute_error(y, lasso_preds)
        lasso_r2 = r2_score(y, lasso_preds) if np.var(y) > 0 else np.nan

        lasso_eff = _recover_effective_coefs(lasso.coef_.astype(float), design_names, neg_pair_map)
        lasso_n_nonzero = int((lasso_eff.abs() > 1e-12).sum())

        lasso_diag_rows.append({
            "ID": str(_id),
            "alpha_used": float(LASSO_ALPHA),
            "MSE": float(lasso_mse),
            "MAE": float(lasso_mae),
            "R2": float(lasso_r2),
            "Nonzero_Coefficients": lasso_n_nonzero,
            "Total_Predictors": p,
            "Dropped_AllZero_Predictors": ", ".join(dropped_all_zero) if dropped_all_zero else ""
        })

        lasso_contrib_frames.append(_lasso_contrib_table(
            _id=str(_id),
            intercept=float(lasso.intercept_),
            effective_coefs=lasso_eff,
            x_sum=x_sum,
            n_obs=n_obs
        ))

        # -------------------------
        # RIDGE
        # -------------------------
        ridge_pipe = _fit_ridge(X_design, y)
        ridge = ridge_pipe.named_steps["model"]

        ridge_preds = ridge_pipe.predict(X_design)
        ridge_mse = mean_squared_error(y, ridge_preds)
        ridge_mae = mean_absolute_error(y, ridge_preds)
        ridge_r2 = r2_score(y, ridge_preds) if np.var(y) > 0 else np.nan

        ridge_eff = _recover_effective_coefs(ridge.coef_.astype(float), design_names, neg_pair_map)

        ridge_diag_rows.append({
            "ID": str(_id),
            "alpha_used": float(RIDGE_ALPHA),
            "MSE": float(ridge_mse),
            "MAE": float(ridge_mae),
            "R2": float(ridge_r2),
            "Total_Predictors": p,
            "Dropped_AllZero_Predictors": ", ".join(dropped_all_zero) if dropped_all_zero else ""
        })

        # Ridge "contribution" tab: keep raw contributions but DO NOT interpret as shares
        # (kept mainly for audit / internal use)
        ridge_rows = []
        ridge_rows.append({
            "ID": str(_id),
            "term": "(Intercept)",
            "value": float(ridge.intercept_),
            "sum_x": np.nan,
            "contribution": float(ridge.intercept_) * int(n_obs),
        })
        for term, coef in ridge_eff.items():
            sx = float(x_sum.get(term, 0.0))
            ridge_rows.append({
                "ID": str(_id),
                "term": term,
                "value": float(coef),
                "sum_x": sx,
                "contribution": float(coef) * sx,
            })
        ridge_contrib_frames.append(pd.DataFrame(ridge_rows).sort_values(["ID", "contribution"], ascending=[True, False]))

        # Ridge directionality (recommended view)
        ridge_dir_frames.append(_ridge_directionality_table(str(_id), ridge_eff, X))

    lasso_contrib = pd.concat(lasso_contrib_frames, ignore_index=True) if lasso_contrib_frames else pd.DataFrame()
    lasso_diag = pd.DataFrame(lasso_diag_rows)

    ridge_contrib = pd.concat(ridge_contrib_frames, ignore_index=True) if ridge_contrib_frames else pd.DataFrame()
    ridge_diag = pd.DataFrame(ridge_diag_rows)
    ridge_dir = pd.concat(ridge_dir_frames, ignore_index=True) if ridge_dir_frames else pd.DataFrame()

    return lasso_contrib, lasso_diag, ridge_contrib, ridge_diag, ridge_dir


def main():
    df = pd.read_excel(INPUT_XLSX, sheet_name=INPUT_SHEET)
    df.columns = df.columns.astype(str).str.strip()

    for c in [ID_COL, Y_COL]:
        if c not in df.columns:
            raise KeyError(f"Missing required column '{c}' in input file.")

    lasso_contrib, lasso_diag, ridge_contrib, ridge_diag, ridge_dir = run(df)

    with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:
        lasso_contrib.to_excel(writer, sheet_name="Lasso_Contributions", index=False)
        lasso_diag.to_excel(writer, sheet_name="Lasso_Diagnostics", index=False)

        ridge_contrib.to_excel(writer, sheet_name="Ridge_Contributions", index=False)
        ridge_diag.to_excel(writer, sheet_name="Ridge_Diagnostics", index=False)

        ridge_dir.to_excel(writer, sheet_name="Ridge_Directionality", index=False)

    print("✅ Export complete")
    print(f"   Output: {OUTPUT_XLSX}")
    print(f"   LASSO_ALPHA={LASSO_ALPHA} | RIDGE_ALPHA={RIDGE_ALPHA}")


if __name__ == "__main__":
    main()
