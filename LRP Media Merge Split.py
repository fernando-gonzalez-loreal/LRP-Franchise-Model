# LRP_Media_Consolidated.py
# Updated to:
# - Split Social and Programmatic at platform level (no rollups in Final Grouping)
# - Rename "Display" -> "Programmatic" everywhere
# - Keep Retail split (Amazon/Target/Walmart) and Search as Google
# - Preserve Spend + Impressions merge and standardized long format output

import pandas as pd
from pathlib import Path

# -------------------------------------------------
# PROJECT PATHS (relative to this file)
# -------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

MEDIA_SPEND_FILE = BASE_DIR / "LRP Media Mapping.xlsx"          # Spend
MEDIA_IMP_FILE   = BASE_DIR / "LRP Media Mapping Imps.xlsx"     # Impressions (rename if needed)

OUTPUT_FILE = BASE_DIR / "LRP Media Consolidated Split.xlsx"
BRAND_NAME = "LRP"   # Change if needed

# -------------------------------------------------
# CONSTANTS
# -------------------------------------------------
WEEK_COL = "Weekly"
FRANCHISE_COL = "Franchise Mapping"

SOCIAL_PLATFORMS = ["Meta", "Pinterest", "Snapchat", "TikTok"]
PROGRAMMATIC_PLATFORMS = ["DV360", "YouTube", "TTD", "AmazonPG"]
RETAIL_PLATFORMS = ["Amazon", "Target", "Walmart"]
SEARCH_COL = "Search"

# Canonical channel names
CHANNEL_SOCIAL = "Social"
CHANNEL_PROG = "Programmatic"
CHANNEL_RETAIL = "Retail"
CHANNEL_SEARCH = "Search"

# Optional platform normalization
PLATFORM_RENAMES = {
    "AmazonPG": "Amazon"  # keep if you want Amazon Programmatic to appear as Platform="Amazon"
}

# -------------------------------------------------
# HELPERS
# -------------------------------------------------
def read_sheet(path: Path, sheet: str) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet)
    df.columns = df.columns.str.strip()
    return df


def ensure_date(df: pd.DataFrame) -> pd.DataFrame:
    df[WEEK_COL] = pd.to_datetime(df[WEEK_COL], errors="coerce")
    return df


def unpivot(df: pd.DataFrame, platforms: list, channel: str, value_name: str) -> pd.DataFrame:
    df = ensure_date(df)

    required_cols = [WEEK_COL, FRANCHISE_COL] + platforms
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in input sheet for channel '{channel}': {missing}")

    long = df[required_cols].melt(
        id_vars=[WEEK_COL, FRANCHISE_COL],
        value_vars=platforms,
        var_name="Platform",
        value_name=value_name
    )

    long[value_name] = pd.to_numeric(long[value_name], errors="coerce").fillna(0)
    long = long[long[value_name] != 0].copy()

    long.rename(columns={
        WEEK_COL: "Week End (Sat)",
        FRANCHISE_COL: "Franchise"
    }, inplace=True)

    long["Channel"] = channel
    return long


# -------------------------------------------------
# BUILD METRIC (Spend or Impressions)
# -------------------------------------------------
def build_metric(file_path: Path, metric_name: str) -> pd.DataFrame:
    frames = []

    # SOCIAL (platform-level)
    social = read_sheet(file_path, "Social")
    frames.append(unpivot(social, SOCIAL_PLATFORMS, CHANNEL_SOCIAL, metric_name))

    # PROGRAMMATIC (platform-level)  [formerly "Display"]
    prog = read_sheet(file_path, "Programmatic")
    prog_long = unpivot(prog, PROGRAMMATIC_PLATFORMS, CHANNEL_PROG, metric_name)
    prog_long["Platform"] = prog_long["Platform"].replace(PLATFORM_RENAMES)
    frames.append(prog_long)

    # RETAIL (platform-level)
    retail = read_sheet(file_path, "Retail")
    frames.append(unpivot(retail, RETAIL_PLATFORMS, CHANNEL_RETAIL, metric_name))

    # SEARCH (already "long-ish": Weekly, Franchise Mapping, Search)
    search = read_sheet(file_path, "Search")
    search = ensure_date(search)

    required_cols = [WEEK_COL, FRANCHISE_COL, SEARCH_COL]
    missing = [c for c in required_cols if c not in search.columns]
    if missing:
        raise ValueError(f"Missing columns in Search sheet: {missing}")

    search = search[[WEEK_COL, FRANCHISE_COL, SEARCH_COL]].copy()
    search[metric_name] = pd.to_numeric(search[SEARCH_COL], errors="coerce").fillna(0)
    search = search[search[metric_name] != 0].copy()

    search.rename(columns={
        WEEK_COL: "Week End (Sat)",
        FRANCHISE_COL: "Franchise"
    }, inplace=True)

    search["Channel"] = CHANNEL_SEARCH
    search["Platform"] = "Google"

    frames.append(search[["Week End (Sat)", "Franchise", "Channel", "Platform", metric_name]])

    final = pd.concat(frames, ignore_index=True)

    # Aggregate in case of duplicates
    final = final.groupby(
        ["Week End (Sat)", "Franchise", "Channel", "Platform"],
        as_index=False
    )[metric_name].sum()

    return final


# -------------------------------------------------
# BUILD CONSOLIDATED FILE
# -------------------------------------------------
def build_consolidated() -> None:
    spend = build_metric(MEDIA_SPEND_FILE, "Spend")
    impr = build_metric(MEDIA_IMP_FILE, "Impressions")

    df = spend.merge(
        impr,
        on=["Week End (Sat)", "Franchise", "Channel", "Platform"],
        how="left"
    )

    df["Impressions"] = df["Impressions"].fillna(0)

    df["Brand"] = BRAND_NAME
    df["Year"] = df["Week End (Sat)"].dt.year
    df["Concat"] = df["Channel"] + "-" + df["Platform"]

    # -----------------------------
    # Landing Page (kept similar to your original intent)
    # -----------------------------
    df["Landing Page"] = "Other"
    df.loc[df["Channel"] == CHANNEL_RETAIL, "Landing Page"] = df["Platform"]
    df.loc[df["Channel"] == CHANNEL_SEARCH, "Landing Page"] = BRAND_NAME
    # If you want Programmatic Amazon (from AmazonPG) to count as Amazon landing page:
    df.loc[(df["Channel"] == CHANNEL_PROG) & (df["Platform"] == "Amazon"), "Landing Page"] = "Amazon"

    # -----------------------------
    # Final Grouping
    # Goal: keep Social and Programmatic split at platform level (no rollups)
    # -----------------------------
    df["Final Grouping"] = None
    df.loc[df["Channel"] == CHANNEL_SOCIAL, "Final Grouping"] = df["Platform"]
    df.loc[df["Channel"] == CHANNEL_PROG, "Final Grouping"] = df["Platform"]
    df.loc[df["Channel"] == CHANNEL_RETAIL, "Final Grouping"] = df["Platform"]
    df.loc[df["Channel"] == CHANNEL_SEARCH, "Final Grouping"] = CHANNEL_SEARCH

    # Column order
    df = df[[
        "Brand", "Franchise", "Channel", "Platform", "Landing Page",
        "Week End (Sat)", "Year", "Spend", "Impressions",
        "Concat", "Final Grouping"
    ]].sort_values(["Week End (Sat)", "Franchise", "Channel", "Platform"])

    df.to_excel(OUTPUT_FILE, index=False)
    print("Media Consolidated file created:", OUTPUT_FILE)


# -------------------------------------------------
# RUN
# -------------------------------------------------
if __name__ == "__main__":
    build_consolidated()
