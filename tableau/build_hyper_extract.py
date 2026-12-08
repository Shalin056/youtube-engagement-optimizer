"""
build_hyper_extract.py — Tableau Extract Builder
==================================================
Regenerates the Tableau-ready CSVs and the .hyper extract
from the project's feature-engineered dataset.

Run:
    python tableau/build_hyper_extract.py

Outputs (all in tableau/):
    youtube_trending_tableau.csv     - clean fact table, Tableau column names
    summary_by_category.csv          - pre-aggregated category KPIs
    summary_weekly.csv               - pre-aggregated weekly time series
    summary_by_creator_tier.csv      - pre-aggregated creator tier KPIs
    summary_hour_weekday.csv         - pre-aggregated hour x weekday matrix
    youtube_engagement.hyper         - Tableau native extract, all 5 tables
                                       (needs `pip install tableauhyperapi`;
                                       the CSVs are written without it)

The data comes from src/bi.py (the same descriptive table as the SQL
database): channel columns are whole-period totals and "Is Viral" = top 25%
of views within the video's trending month. Descriptive only, never model inputs.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from src.bi import build_bi_table

TABLEAU_DIR = os.path.dirname(__file__)


def build_fact_table(raw: pd.DataFrame = None) -> pd.DataFrame:
    """Shared BI table, renamed to readable Tableau column names."""
    print("[1] Loading dataset + features ...")
    df = build_bi_table(raw)

    print("[2] Building Tableau-friendly fact table ...")
    t = pd.DataFrame()
    t["Video ID"]                  = df["video_id"]
    t["Channel"]                   = df["channel_title"]
    t["Category"]                  = df["category"]
    t["Publish Date"]              = df["publish_time"].dt.tz_localize(None)
    t["Publish Hour"]              = df["publish_hour"]
    t["Publish Weekday"]           = df["publish_weekday"].map({
        0: "Monday", 1: "Tuesday", 2: "Wednesday", 3: "Thursday",
        4: "Friday", 5: "Saturday", 6: "Sunday",
    })
    t["Publish Month"]             = df["publish_month"]
    t["Publish Quarter"]           = df["publish_quarter"]
    t["Is Weekend"]                = df["is_weekend"].map({0: "No", 1: "Yes"})
    t["Is Peak Hour (14-17 UTC)"]  = df["is_peak_hour"].map({0: "No", 1: "Yes"})

    t["Views"]      = df["views"]
    t["Likes"]       = df["likes"]
    t["Dislikes"]    = df["dislikes"]
    t["Comments"]    = df["comment_count"]
    t["Tag Count"]   = df["tag_count"]

    t["Like Ratio"]       = df["like_ratio"]
    t["Dislike Ratio"]    = df["dislike_ratio"]
    t["Comment Ratio"]    = df["comment_ratio"]
    t["Engagement Rate"]  = df["engagement_rate"]
    t["Virality Index"]   = df["virality_index"]

    t["Comments Disabled"] = df["comments_disabled"].map({True: "Yes", False: "No"})
    t["Ratings Disabled"]  = df["ratings_disabled"].map({True: "Yes", False: "No"})

    # Whole-period channel totals (names kept so the .twb workbook still binds)
    t["Channel Trending Count"] = df["channel_total_trending"]
    t["Channel Avg Views"]      = df["channel_period_avg_views"].round(0)
    t["Channel Avg Engagement"] = df["channel_period_avg_engagement"]
    t["Creator Tier"] = np.select(
        [df["channel_total_trending"] >= 10,
         df["channel_total_trending"] >= 5,
         df["channel_total_trending"] >= 2],
        ["Top Tier (10+)", "Mid Tier (5-9)", "Rising (2-4)"],
        default="Long Tail (1)",
    )

    t["Tag Diversity Score"] = df["tag_diversity_score"]
    t["Has Brand Tags"]      = df["has_brand_tags"].map({0: "No", 1: "Yes"})
    t["Days to Trend"]       = df["days_to_trend"]
    t["First Trending Date"] = df["trending_dt"]

    t["Is Viral (Top 25% Views)"] = df["viral"].map({0: "No", 1: "Yes"})

    t["Tag Count Bucket"] = pd.cut(
        df["tag_count"], bins=[0, 5, 10, 15, 20, 30, 75],
        labels=["0-5", "6-10", "11-15", "16-20", "21-30", "30+"],
        include_lowest=True,
    ).astype(str)

    return t


def build_summaries(t: pd.DataFrame) -> dict:
    """Build the 4 pre-aggregated summary tables."""
    print("[3] Building summary tables ...")

    cat_summary = t.groupby("Category").agg(
        Videos=("Video ID", "count"),
        Median_Views=("Views", "median"),
        Mean_Views=("Views", "mean"),
        Mean_Engagement_Rate=("Engagement Rate", "mean"),
        Mean_Like_Ratio=("Like Ratio", "mean"),
        Viral_Rate=("Is Viral (Top 25% Views)", lambda x: (x == "Yes").mean()),
    ).round(4).reset_index().sort_values("Median_Views", ascending=False)

    t = t.copy()
    # Weekly series by the week a video FIRST TRENDED: always inside the data
    # collection window (some real videos were published years earlier).
    # The column keeps its old name so the workbook still binds.
    t["Publish Week"] = t["First Trending Date"].dt.to_period("W").dt.start_time
    weekly_summary = t.groupby("Publish Week").agg(
        Videos=("Video ID", "count"),
        Mean_Views=("Views", "mean"),
        Viral_Rate=("Is Viral (Top 25% Views)", lambda x: (x == "Yes").mean()),
        Mean_Engagement_Rate=("Engagement Rate", "mean"),
    ).round(4).reset_index()

    tier_summary = t.groupby("Creator Tier").agg(
        Videos=("Video ID", "count"),
        Unique_Channels=("Channel", "nunique"),
        Mean_Views=("Views", "mean"),
        Mean_Engagement_Rate=("Engagement Rate", "mean"),
        Viral_Rate=("Is Viral (Top 25% Views)", lambda x: (x == "Yes").mean()),
    ).round(4).reset_index()

    hour_weekday = t.groupby(["Publish Weekday", "Publish Hour"]).agg(
        Mean_Views=("Views", "mean"),
        Viral_Rate=("Is Viral (Top 25% Views)", lambda x: (x == "Yes").mean()),
        Videos=("Video ID", "count"),
    ).round(4).reset_index()

    return {
        "summary_by_category": cat_summary,
        "summary_weekly": weekly_summary,
        "summary_by_creator_tier": tier_summary,
        "summary_hour_weekday": hour_weekday,
    }


def save_csvs(main: pd.DataFrame, summaries: dict):
    print("[4] Saving CSVs ...")
    main.to_csv(os.path.join(TABLEAU_DIR, "youtube_trending_tableau.csv"), index=False)
    for name, df in summaries.items():
        df.to_csv(os.path.join(TABLEAU_DIR, f"{name}.csv"), index=False)
    print(f"     Saved 5 CSVs to {TABLEAU_DIR}/")


def build_hyper(main: pd.DataFrame, summaries: dict):
    print("[5] Building .hyper extract ...")
    from tableauhyperapi import (
        HyperProcess, Telemetry, Connection, CreateMode,
        TableDefinition, SqlType, Inserter, TableName, NULLABLE,
    )
    hyper_path = os.path.join(TABLEAU_DIR, "youtube_engagement.hyper")

    def pandas_to_hyper_type(dtype, colname):
        if "datetime" in str(dtype):
            return SqlType.date() if colname == "Publish Week" else SqlType.timestamp()
        elif "int" in str(dtype):
            return SqlType.big_int()
        elif "float" in str(dtype):
            return SqlType.double()
        else:
            return SqlType.text()

    with HyperProcess(telemetry=Telemetry.DO_NOT_SEND_USAGE_DATA_TO_TABLEAU) as hyper:
        with Connection(endpoint=hyper.endpoint, database=hyper_path,
                         create_mode=CreateMode.CREATE_AND_REPLACE) as connection:

            connection.catalog.create_schema("Extract")

            def write_table(df, table_name):
                cols = [
                    TableDefinition.Column(c, pandas_to_hyper_type(df[c].dtype, c), NULLABLE)
                    for c in df.columns
                ]
                table_def = TableDefinition(TableName("Extract", table_name), cols)
                connection.catalog.create_table(table_def)

                with Inserter(connection, table_def) as inserter:
                    for row in df.itertuples(index=False, name=None):
                        clean_row = []
                        for val, c in zip(row, df.columns):
                            if pd.isna(val):
                                clean_row.append(None)
                            elif "datetime" in str(df[c].dtype):
                                clean_row.append(val.to_pydatetime())
                            else:
                                clean_row.append(val)
                        inserter.add_row(clean_row)
                    inserter.execute()
                print(f"     Wrote 'Extract.{table_name}': {len(df):,} rows")

            write_table(main, "Videos")
            write_table(summaries["summary_by_category"],     "Summary_Category")
            write_table(summaries["summary_weekly"],            "Summary_Weekly")
            write_table(summaries["summary_by_creator_tier"],  "Summary_CreatorTier")
            write_table(summaries["summary_hour_weekday"],     "Summary_HourWeekday")

    size_kb = os.path.getsize(hyper_path) / 1024
    print(f"\n     Hyper extract: {hyper_path}  ({size_kb:.0f} KB)")


if __name__ == "__main__":
    print("=" * 60)
    print("  TABLEAU EXTRACT BUILDER")
    print("=" * 60)

    main_table = build_fact_table()
    summaries  = build_summaries(main_table)
    save_csvs(main_table, summaries)
    try:
        build_hyper(main_table, summaries)
    except ImportError:
        print()
        print("[5] tableauhyperapi is not installed - CSVs written, .hyper NOT rebuilt.")
        print("    pip install tableauhyperapi   then re-run to refresh the extract.")

    print()
    print("=" * 60)
    print("  Done. Open youtube_engagement.hyper (or the CSVs) in Tableau Desktop.")
    print("=" * 60)
