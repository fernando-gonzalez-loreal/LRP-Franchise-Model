# LRP_Media_Consolidated.py

import pandas as pd
from pathlib import Path

# -------------------------------------------------
# PROJECT PATHS (relative to this file)
# -------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

MEDIA_SPEND_FILE = BASE_DIR / "LRP Media Mapping.xlsx"          # Spend
MEDIA_IMP_FILE   = BASE_DIR / "LRP Media Mapping Imps.xlsx"     # Impressions (rename if needed)
WEEK_MAPPING_FILE = BASE_DIR / "BCL LRP DATA PULL.xlsx"         # Optional – if week mapping lives here

OUTPUT_FILE = BASE_DIR / "LRP Media Consolidated.xlsx"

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


# -------------------------------------------------
# HELPERS
# -------------------------------------------------
def read_sheet(path, sheet):
    df = pd.read_excel(path, sheet_name=sheet)
    df.columns = df.columns.str.strip()
    return df


def ensure_date(df):
    df[WEEK_COL] = pd.to_datetime(df[WEEK_COL], errors="coerce")
    return df


def unpivot(df, platforms, channel, value_name):
    df = ensure_date(df)

    long = df[[WEEK_COL, FRANCHISE_COL] + platforms].melt(
        id_vars=[WEEK_COL, FRANCHISE_COL],
        value_vars=platforms,
        var_name="Platform",
        value_name=value_name
    )

    long[value_name] = pd.to_numeric(long[value_name], errors="coerce").fillna(0)
    long = long[long[value_name] != 0]

    long.rename(columns={
        WEEK_COL: "Week End (Sat)",
        FRANCHISE_COL: "Franchise"
    }, inplace=True)

    long["Channel"] = channel

    return long


# -------------------------------------------------
# BUILD METRIC (Spend or Impressions)
# -------------------------------------------------
def build_metric(file_path, metric_name):

    frames = []

    # SOCIAL
    social = read_sheet(file_path, "Social")
    frames.append(unpivot(social, SOCIAL_PLATFORMS, "Social", metric_name))

    # PROGRAMMATIC → DISPLAY
    prog = read_sheet(file_path, "Programmatic")
    prog_long = unpivot(prog, PROGRAMMATIC_PLATFORMS, "Display", metric_name)
    prog_long["Platform"] = prog_long["Platform"].replace({"AmazonPG": "Amazon"})
    frames.append(prog_long)

    # RETAIL
    retail = read_sheet(file_path, "Retail")
    frames.append(unpivot(retail, RETAIL_PLATFORMS, "Retail", metric_name))

    # SEARCH (already long)
    search = read_sheet(file_path, "Search")
    search = ensure_date(search)
    search = search[[WEEK_COL, FRANCHISE_COL, SEARCH_COL]]
    search[metric_name] = pd.to_numeric(search[SEARCH_COL], errors="coerce").fillna(0)
    search = search[search[metric_name] != 0]

    search.rename(columns={
        WEEK_COL: "Week End (Sat)",
        FRANCHISE_COL: "Franchise"
    }, inplace=True)

    search["Channel"] = "Search"
    search["Platform"] = "Google"

    frames.append(search[["Week End (Sat)", "Franchise", "Channel", "Platform", metric_name]])

    final = pd.concat(frames, ignore_index=True)

    final = final.groupby(
        ["Week End (Sat)", "Franchise", "Channel", "Platform"],
        as_index=False
    )[metric_name].sum()

    return final


# -------------------------------------------------
# BUILD CONSOLIDATED FILE
# -------------------------------------------------
def build_consolidated():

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

    # Landing Page
    df["Landing Page"] = "Other"
    df.loc[df["Channel"] == "Retail", "Landing Page"] = df["Platform"]
    df.loc[df["Channel"] == "Search", "Landing Page"] = BRAND_NAME
    df.loc[(df["Channel"] == "Display") & (df["Platform"] == "Amazon"), "Landing Page"] = "Amazon"

    # Final Grouping
    df["Final Grouping"] = None

    df.loc[(df["Channel"] == "Social") & (df["Platform"] == "Pinterest"), "Final Grouping"] = "Pinterest"
    df.loc[(df["Channel"] == "Social") & (df["Platform"] != "Pinterest"), "Final Grouping"] = "Social"

    df.loc[(df["Channel"] == "Display") & (df["Platform"] == "Amazon"), "Final Grouping"] = "Amazon"
    df.loc[(df["Channel"] == "Display") & (df["Platform"] != "Amazon"), "Final Grouping"] = "Display"

    df.loc[df["Channel"] == "Retail", "Final Grouping"] = df["Platform"]
    df.loc[df["Channel"] == "Search", "Final Grouping"] = "Search"

    # Column order
    df = df[[
        "Brand", "Franchise", "Channel", "Platform", "Landing Page",
        "Week End (Sat)", "Year", "Spend", "Impressions",
        "Concat", "Final Grouping"
    ]]

    df.to_excel(OUTPUT_FILE, index=False)
    print("Media Consolidated file created:", OUTPUT_FILE)


# -------------------------------------------------
# RUN
# -------------------------------------------------
if __name__ == "__main__":
    build_consolidated()
