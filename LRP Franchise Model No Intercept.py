import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.linear_model import LassoCV, lasso_path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error


# =============================
# Config (edit to your file names)
# =============================
BASE_DIR = Path(__file__).resolve().parent

INPUT_XLSX = BASE_DIR / "LRP_Lasso_Input.xlsx"          # <-- update if needed
INPUT_SHEET = 0                                               # first sheet

OUTPUT_XLSX = BASE_DIR / "LRP_Model_NoIntercept.xlsx"         # <-- output

ID_COL = "ID"
WEEK_COL = "Week"
Y_COL = "Units"

BASELINE_VAR = "yhat"

# Only these can be negative (baseline is NOT included here)
ALLOWED_NEGATIVES = {"Average_Price", "Promo"}

# Controls (match your R defaults)
CORR_THRESH = 0.85
NEAR_ZERO_SD = 1e-8
TINY_COEF_PATH = 1e-6
TOP_N_CORR = 10

# CV / solver controls
N_FOLDS = 5
RANDOM_STATE = 42
MAX_ITER = 20000


# =============================
# Helpers
# =============================
def norm_week(s):
    return pd.to_datetime(s, errors="coerce").dt.normalize()

def pick_reason(flags: dict) -> str:
    # First True in the same priority order as your R flags
    for k, v in flags.items():
        if bool(v):
            return k
    return "Regularized at λ.min"

def reason_sentence(reason_key, var, _id, corr_with=None, corr_val=np.nan):
    fmt_corr = ""
    if corr_with is not None and pd.notna(corr_val):
        fmt_corr = f" It is highly correlated with '{corr_with}' (r={corr_val:.3f})."

    if reason_key == "Removed prefit (all-zero)":
        return f"‘{var}’ was dropped before modeling because it had all zeros in ID ‘{_id}’."
    if reason_key == "Near-zero variance":
        return f"‘{var}’ was dropped because it barely varies in ID ‘{_id}’, so it cannot explain changes in sales."
    if reason_key == "Non-negativity clamped":
        return f"‘{var}’ would only help with a negative coefficient, but negatives are not allowed, so it was set to zero in ID ‘{_id}’."
    if reason_key == "Scale-sensitive":
        return f"‘{var}’ only looked useful on the raw scale; after standardization it lost signal and was dropped in ID ‘{_id}’."
    if reason_key == "High collinearity":
        return f"‘{var}’ is redundant in ID ‘{_id}’.{fmt_corr}"
    if reason_key == "Regularized at λ.min":
        return f"‘{var}’ showed weak signal at tiny penalties but not enough to survive cross-validated λ.min in ID ‘{_id}’."
    if reason_key == "No unique signal":
        return f"‘{var}’ did not add unique predictive information anywhere along the path in ID ‘{_id}’."
    return f"‘{var}’ was removed due to regularization in ID ‘{_id}’."

def coerce_numeric_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out

def build_design_matrix(X: pd.DataFrame, allowed_negatives: set[str]) -> tuple[np.ndarray, list[str], dict[str, tuple[int,int]]]:
    """
    Reparameterization to allow some variables to be negative while using positive=True Lasso.
    For allowed-negative variables, create x__pos and x__neg = -x.
    Effective coef: beta = beta_pos - beta_neg.
    """
    cols = []
    names = []
    neg_pair_map = {}

    for col in X.columns:
        x = X[col].to_numpy(dtype=float)

        if col in allowed_negatives:
            pos_name = f"{col}__pos"
            neg_name = f"{col}__neg"
            cols.append(x)
            cols.append(-x)
            names.extend([pos_name, neg_name])
            neg_pair_map[col] = (len(names) - 2, len(names) - 1)
        else:
            cols.append(x)
            names.append(col)

    X_design = np.column_stack(cols) if cols else np.empty((len(X), 0))
    return X_design, names, neg_pair_map

def recover_effective_coefs(beta_design: np.ndarray, design_names: list[str], neg_pair_map: dict[str, tuple[int,int]]) -> pd.Series:
    eff = {}

    # non-expanded variables
    for name, b in zip(design_names, beta_design):
        if name.endswith("__pos") or name.endswith("__neg"):
            continue
        eff[name] = float(b)

    # expanded variables
    for orig, (i_pos, i_neg) in neg_pair_map.items():
        eff[orig] = float(beta_design[i_pos]) - float(beta_design[i_neg])

    return pd.Series(eff)

def lambda_1se_from_mse_path(alphas: np.ndarray, mse_path: np.ndarray) -> float:
    """
    sklearn analogue of glmnet lambda.1se:
    largest alpha with mean CV MSE within 1 SE of the minimum mean CV MSE.
    """
    mean_mse = mse_path.mean(axis=1)
    se_mse = mse_path.std(axis=1, ddof=1) / np.sqrt(mse_path.shape[1])

    idx_min = int(np.argmin(mean_mse))
    thr = mean_mse[idx_min] + se_mse[idx_min]

    eligible = np.where(mean_mse <= thr)[0]
    if len(eligible) == 0:
        return float(alphas[idx_min])

    # alphas typically descending; first eligible is largest alpha
    return float(alphas[int(eligible[0])])


# =============================
# Core per-ID runner
# =============================
def run_per_id(df_one: pd.DataFrame) -> dict:
    _id = str(df_one[ID_COL].iloc[0])

    # ---- Sum of each predictor for contributions later ----
    # match R: sum across all predictors excluding Week/UNITS/ID
    df_sums = (
        df_one.copy()
        .assign(ID=df_one[ID_COL].astype(str))
        .drop(columns=[WEEK_COL], errors="ignore")
        .groupby("ID", as_index=False)
        .sum(numeric_only=True)
        .melt(id_vars=["ID"], var_name="term", value_name="sum_x")
    )
    df_sums = df_sums.loc[~df_sums["term"].isin([ID_COL, Y_COL])].copy()

    # ---- Modeling frame ----
    df_mod = df_one.drop(columns=[ID_COL, WEEK_COL], errors="ignore").copy()

    if BASELINE_VAR not in df_mod.columns:
        raise ValueError(f"Baseline variable '{BASELINE_VAR}' not found for ID={_id}")

    # y and X
    y = pd.to_numeric(df_mod[Y_COL], errors="coerce").to_numpy(dtype=float)
    X = df_mod.drop(columns=[Y_COL], errors="ignore").copy()
    X = coerce_numeric_df(X)

    # Remove all-zero columns (prefit)
    sums_abs = X.abs().sum(axis=0, skipna=True)
    removed_prefit = sums_abs[sums_abs == 0].index.tolist()
    X = X.drop(columns=removed_prefit, errors="ignore")

    # Early out
    if X.shape[1] == 0:
        return {
            "overview": pd.DataFrame([{"ID": _id, "R2": np.nan, "Nonzero": 0, "TotalPred": 0, "Lambda_Min": np.nan}]),
            "diagnostics": pd.DataFrame(),
            "contributions": pd.DataFrame(),
            "dropped_reasons": pd.DataFrame(),
            "correlations": pd.DataFrame(),
        }

    # Drop rows with NA y; fill X NA with 0
    valid = ~np.isnan(y)
    y = y[valid]
    X = X.loc[valid].copy().fillna(0.0)

    # Enforce NO INTERCEPT by centering y (robust across sklearn versions)
    y = y - np.mean(y)

    # SDs on raw X (near-zero var)
    sds = X.std(axis=0).to_dict()

    # Correlation matrix on raw X
    cm = None
    try:
        cm = X.corr()
    except Exception:
        cm = None

    # Build constrained design matrix
    # Baseline is constrained non-negative by default (NOT in allowed negatives)
    X_design, design_names, neg_pair_map = build_design_matrix(X, ALLOWED_NEGATIVES)

    # Constrained, standardized
    scaler = StandardScaler(with_mean=True, with_std=True)
    X_std = scaler.fit_transform(X_design)

    lasso_cv_std = LassoCV(
        alphas=None,
        cv=N_FOLDS,
        random_state=RANDOM_STATE,
        positive=True,
        max_iter=MAX_ITER,
        n_jobs=None,
    )
    lasso_cv_std.fit(X_std, y)

    # Constrained, raw
    lasso_cv_raw = LassoCV(
        alphas=lasso_cv_std.alphas_,
        cv=N_FOLDS,
        random_state=RANDOM_STATE,
        positive=True,
        max_iter=MAX_ITER,
        n_jobs=None,
    )
    lasso_cv_raw.fit(X_design, y)

    # Unconstrained, standardized
    lasso_cv_uncon = LassoCV(
        alphas=lasso_cv_std.alphas_,
        cv=N_FOLDS,
        random_state=RANDOM_STATE,
        positive=False,
        max_iter=MAX_ITER,
        n_jobs=None,
    )
    lasso_cv_uncon.fit(X_std, y)

    # Path on constrained standardized
    _, coefs_path, _ = lasso_path(
        X_std, y,
        alphas=lasso_cv_std.alphas_,
        positive=True,
        max_iter=MAX_ITER,
    )
    max_abs_path = np.max(np.abs(coefs_path), axis=1)
    max_abs_path = dict(zip(design_names, max_abs_path))

    # Metrics at alpha_min
    yhat = lasso_cv_std.predict(X_std)
    mse = mean_squared_error(y, yhat)
    mae = mean_absolute_error(y, yhat)
    r2 = 1 - np.sum((y - yhat) ** 2) / np.sum((y - np.mean(y)) ** 2) if np.var(y) > 0 else np.nan

    alpha_min = float(lasso_cv_std.alpha_)
    alpha_1se = lambda_1se_from_mse_path(lasso_cv_std.alphas_, lasso_cv_std.mse_path_)
    cv_error = float(lasso_cv_std.mse_path_.mean(axis=1).min())

    # Effective coefs in original variable space
    beta_eff = recover_effective_coefs(lasso_cv_std.coef_, design_names, neg_pair_map)
    beta_eff_raw = recover_effective_coefs(lasso_cv_raw.coef_, design_names, neg_pair_map)
    beta_eff_uncon = recover_effective_coefs(lasso_cv_uncon.coef_, design_names, neg_pair_map)

    # Selected vs dropped
    selected = beta_eff[beta_eff != 0].index.tolist()
    dropped = [c for c in X.columns if c not in selected]

    overview = pd.DataFrame([{
        "ID": _id,
        "R2": r2,
        "Nonzero": int((beta_eff != 0).sum()),
        "TotalPred": int(X.shape[1]),
        "Lambda_Min": alpha_min,
    }])

    diagnostics = pd.DataFrame([{
        "ID": _id,
        "MSE": mse,
        "MAE": mae,
        "R2": r2,
        "CV_Error": cv_error,
        "Lambda_Min": alpha_min,
        "Lambda_1SE": alpha_1se,
        "Nonzero_Coefficients": int((beta_eff != 0).sum()),
        "Total_Predictors": int(X.shape[1]),
    }])

    # Contributions (no intercept)
    coef_tbl = pd.DataFrame({"term": beta_eff.index, "value": beta_eff.values})
    coef_tbl = coef_tbl.loc[coef_tbl["value"] != 0].copy()
    coef_tbl["ID"] = _id

    contributions = (
        coef_tbl.merge(df_sums, how="left", on=["ID", "term"])
        .assign(sum_x=lambda d: d["sum_x"].fillna(0.0))
        .assign(contribution=lambda d: d["value"] * d["sum_x"])
    )
    denom = contributions["contribution"].sum(skipna=True)
    contributions["percent_contribution"] = contributions["contribution"] / denom if denom != 0 else np.nan
    contributions = contributions[["ID", "term", "value", "sum_x", "contribution", "percent_contribution"]].sort_values(
        ["ID", "contribution"], ascending=[True, False]
    )

    # Dropped reasons and correlations (top-N vs selected)
    dropped_rows = []
    corr_rows = []

    for v in dropped:
        # most correlated selected
        corr_with = None
        corr_val = np.nan
        if cm is not None and len(selected) > 0 and v in cm.index:
            cs = cm.loc[v, [s for s in selected if s in cm.columns]].dropna()
            if len(cs) > 0:
                j = int(np.argmax(np.abs(cs.values)))
                corr_with = cs.index[j]
                corr_val = float(cs.iloc[j])

        flags = {
            "Removed prefit (all-zero)": v in removed_prefit,
            "Near-zero variance": (v not in removed_prefit) and (pd.isna(sds.get(v, np.nan)) or float(sds.get(v, 0.0)) < NEAR_ZERO_SD),
            "Non-negativity clamped": (v not in removed_prefit)
                and (float(beta_eff.get(v, 0.0)) == 0.0)
                and (v not in ALLOWED_NEGATIVES)
                and (pd.notna(beta_eff_uncon.get(v, np.nan)))
                and (float(beta_eff_uncon.get(v, 0.0)) < 0.0),
            "Scale-sensitive": (v not in removed_prefit)
                and (float(beta_eff.get(v, 0.0)) == 0.0)
                and (pd.notna(beta_eff_raw.get(v, np.nan)))
                and (float(beta_eff_raw.get(v, 0.0)) != 0.0),
            "High collinearity": (v not in removed_prefit)
                and (float(beta_eff.get(v, 0.0)) == 0.0)
                and (pd.notna(corr_val))
                and (abs(corr_val) >= CORR_THRESH),
            "Regularized at λ.min": (v not in removed_prefit)
                and (float(beta_eff.get(v, 0.0)) == 0.0)
                and (pd.notna(max_abs_path.get(v, np.nan)))
                and (float(max_abs_path.get(v, 0.0)) > TINY_COEF_PATH),
            "No unique signal": (v not in removed_prefit)
                and (float(beta_eff.get(v, 0.0)) == 0.0)
                and (pd.isna(max_abs_path.get(v, np.nan)) or float(max_abs_path.get(v, 0.0)) <= TINY_COEF_PATH),
        }

        reason_key = pick_reason(flags)

        dropped_rows.append({
            "ID": _id,
            "Variable": v,
            "Primary_Reason": reason_key,
            "Explanation": reason_sentence(reason_key, v, _id, corr_with, corr_val),
            "Most_Correlated_Selected": corr_with,
            "Correlation": corr_val,
        })

        # correlations top-N
        if cm is None or len(selected) == 0 or v not in cm.index:
            corr_rows.append({"ID": _id, "Variable": v, "Other_Var": np.nan, "Correlation": np.nan})
        else:
            cs = cm.loc[v, [s for s in selected if s in cm.columns]].dropna()
            if len(cs) == 0:
                corr_rows.append({"ID": _id, "Variable": v, "Other_Var": np.nan, "Correlation": np.nan})
            else:
                tmp = pd.DataFrame({
                    "ID": _id,
                    "Variable": v,
                    "Other_Var": cs.index.values,
                    "Correlation": cs.values.astype(float),
                }).sort_values("Correlation", key=lambda s: np.abs(s), ascending=False).head(TOP_N_CORR)
                corr_rows.append(tmp)

    dropped_reasons = pd.DataFrame(dropped_rows).sort_values(
        ["ID", "Primary_Reason", "Correlation"], ascending=[True, True, False]
    )

    correlations = pd.concat(
        [r if isinstance(r, pd.DataFrame) else pd.DataFrame([r]) for r in corr_rows],
        ignore_index=True
    ).sort_values(["ID", "Variable"], ascending=[True, True])

    return {
        "overview": overview,
        "diagnostics": diagnostics,
        "contributions": contributions,
        "dropped_reasons": dropped_reasons,
        "correlations": correlations,
    }


# =============================
# Run all IDs + write workbook
# =============================
def main():
    df = pd.read_excel(INPUT_XLSX, sheet_name=INPUT_SHEET)
    df.columns = df.columns.astype(str).str.strip()

    # Required cols
    for c in [ID_COL, Y_COL, BASELINE_VAR]:
        if c not in df.columns:
            raise KeyError(f"Missing required column '{c}' in input file.")

    if WEEK_COL in df.columns:
        df[WEEK_COL] = norm_week(df[WEEK_COL])

    df[ID_COL] = df[ID_COL].astype(str)

    ids = df[ID_COL].dropna().unique().tolist()

    out_list = []
    for _id in ids:
        out_list.append(run_per_id(df.loc[df[ID_COL] == _id].copy()))

    Overview = pd.concat([o["overview"] for o in out_list], ignore_index=True)
    Diagnostics = pd.concat([o["diagnostics"] for o in out_list if not o["diagnostics"].empty], ignore_index=True)
    Contributions = pd.concat([o["contributions"] for o in out_list if not o["contributions"].empty], ignore_index=True)
    Dropped_Reasons = pd.concat([o["dropped_reasons"] for o in out_list if not o["dropped_reasons"].empty], ignore_index=True)
    Correlations = pd.concat([o["correlations"] for o in out_list if not o["correlations"].empty], ignore_index=True)

    with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:
        Overview.to_excel(writer, sheet_name="Overview", index=False)
        Diagnostics.to_excel(writer, sheet_name="Diagnostics", index=False)
        Contributions.to_excel(writer, sheet_name="Contributions", index=False)
        Dropped_Reasons.to_excel(writer, sheet_name="Dropped_Reasons", index=False)
        Correlations.to_excel(writer, sheet_name="Correlations", index=False)

    print(f"\nExported:\n{OUTPUT_XLSX}\n")
    print(f"IDs modeled: {len(Diagnostics)}")


if __name__ == "__main__":
    main()
