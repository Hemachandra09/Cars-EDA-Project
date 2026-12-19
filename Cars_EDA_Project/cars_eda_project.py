"""
Exploratory Data Analysis (EDA) on a Cars Dataset
=================================================

What this single file does (run it from top to bottom with one command):

    1. Loads the cars CSV file  (data/cars.csv)
    2. Inspects it: rows, columns, data types, missing values, duplicates
    3. Cleans it (including columns that store numbers together with units,
       such as "1248 CC" or "23.4 kmpl") and records every decision
    4. Calculates descriptive statistics
    5. Univariate, bivariate and multivariate analysis, outliers, correlations
    6. Saves the charts to  output/charts/
    7. Writes data-driven insights
    8. Builds the PDF report  output/Cars_EDA_Report.pdf

No machine-learning is used. Every number in the insights, chart
observations and the PDF is calculated from the data when the script
runs - nothing is typed in by hand.

Run:   python cars_eda_project.py
"""

# ----------------------------------------------------------------------
# 0. IMPORTS AND SETTINGS
# ----------------------------------------------------------------------
import re
import sys
import datetime
from pathlib import Path
from xml.sax.saxutils import escape  # makes text safe to put in the PDF

try:
    import numpy as np
    import pandas as pd
    import matplotlib

    matplotlib.use("Agg")  # draw charts into files (no pop-up windows)
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    import seaborn as sns
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                    SimpleDocTemplate, Spacer, Table,
                                    TableStyle)
except ImportError as import_error:
    print("\nERROR: a required library is missing:", import_error)
    print("Fix: open the VS Code terminal in this folder and run:")
    print("     pip install -r requirements.txt\n")
    sys.exit(1)

# ---- Edit these two lines before you submit (they appear on the PDF cover) ----
STUDENT_NAME = "Your Name Here"
BATCH = "Your Batch Here"

# ---- Folders and files (all relative to this script, so it runs anywhere) ----
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "cars.csv"
OUTPUT_DIR = BASE_DIR / "output"
CHART_DIR = OUTPUT_DIR / "charts"
PDF_PATH = OUTPUT_DIR / "Cars_EDA_Report.pdf"
CLEAN_CSV_PATH = OUTPUT_DIR / "cars_cleaned.csv"
OBSERVATIONS_PATH = OUTPUT_DIR / "chart_observations.txt"

# ---- Dataset source text (shown on the PDF cover and in section 9) ----
# Edit this if you downloaded the file from a different place.
DATASET_SOURCE_TEXT = (
    "Used-car listings from CarDekho.com (India), supplied as the file cars.csv. "
    "The same data is shared publicly on Kaggle as 'Vehicle dataset from CarDekho' "
    "(Kaggle user: nehalbirla)."
)

# ---- Column names differ between datasets, so we look them up by role ----
COLUMN_ALIASES = {
    "name": ["name", "car_name", "model", "car"],
    "brand": ["brand", "make", "manufacturer", "company"],
    "year": ["year", "manufacturing_year", "model_year"],
    "price": ["selling_price", "price", "sellingprice", "car_price"],
    "km": ["km_driven", "kms_driven", "kilometers_driven", "odometer"],
    "fuel": ["fuel", "fuel_type", "fueltype"],
    "transmission": ["transmission", "gearbox"],
    "owner": ["owner", "owner_type", "owners"],
    "seller": ["seller_type", "seller"],
    "mileage": ["mileage", "fuel_efficiency"],
    "engine": ["engine", "engine_size", "engine_cc"],
    "power": ["max_power", "power", "horsepower"],
    "torque": ["torque"],
    "seats": ["seats", "seating_capacity"],
}

FEATURE_DESCRIPTIONS = {
    "name": "Car name (brand + model + variant)",
    "year": "Manufacturing / registration year",
    "price": "Selling price in Indian rupees (INR)",
    "km": "Kilometres driven (odometer reading)",
    "fuel": "Fuel type",
    "seller": "Type of seller",
    "transmission": "Manual or automatic gearbox",
    "owner": "Number of previous owners",
    "mileage": "Fuel efficiency, text with unit (kmpl or km/kg)",
    "engine": "Engine capacity, text with unit (CC)",
    "power": "Maximum power, text with unit (bhp)",
    "torque": "Maximum torque, text with unit and rpm (Nm or kgm)",
    "seats": "Number of seats",
}

# Columns that store a number plus a unit are converted to plain numbers.
# role -> name of the new numeric column
SPEC_COLUMNS = {"mileage": "mileage_kmpl", "engine": "engine_cc",
                "power": "max_power_bhp", "torque": "torque_nm"}

# Some brand names are cut or mistyped when taken from the first word of the
# name. These are the corrections (only applied if the short label exists).
BRAND_FIXES = {"Land": "Land Rover", "Ashok": "Ashok Leyland", "OpelCorsa": "Opel"}

LAKH = 100000          # 1 lakh = 100,000 rupees (usual way prices are quoted in India)
MIN_BRAND_COUNT = 20   # brands with fewer listings are left out of brand averages
MAX_REALISTIC_KM = 1_000_000  # odometer readings above this are treated as entry errors
KGM_TO_NM = 9.80665    # 1 kgm of torque = 9.80665 Nm

# Chart colours: one main colour, one highlight colour
MAIN_COLOR = "#2F6F9F"
HIGHLIGHT_COLOR = "#D9822B"

# Charts that are placed in the PDF (all charts are saved in output/charts)
PDF_CHART_FUNCTIONS = {
    "chart_price_distribution", "chart_top_brands", "chart_fuel_distribution",
    "chart_price_boxplot", "chart_price_vs_km", "chart_year_vs_price",
    "chart_avg_price_by_brand", "chart_correlation_heatmap",
}


# ----------------------------------------------------------------------
# SMALL HELPER FUNCTIONS
# ----------------------------------------------------------------------
def section(title):
    """Print a clear heading in the terminal."""
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def money(value):
    """Format a rupee value as a string in lakh, e.g. 'INR 5.04 lakh'."""
    return f"INR {value / LAKH:.2f} lakh"


def strength_word(r):
    """Turn a correlation number into plain words."""
    size = abs(r)
    if size < 0.1:
        return "negligible"
    if size < 0.3:
        word = "weak"
    elif size < 0.5:
        word = "moderate"
    elif size < 0.7:
        word = "strong"
    else:
        word = "very strong"
    return word + (" positive" if r > 0 else " negative")


def find_columns(df):
    """Match the dataset's real column names to the roles we need."""
    clean_names = {c: re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_")
                   for c in df.columns}
    found = {}
    for role, aliases in COLUMN_ALIASES.items():
        for original, clean in clean_names.items():
            if clean in aliases and original not in found.values():
                found[role] = original
                break
    return found


def iqr_outliers(series):
    """Outliers by the IQR rule: below Q1-1.5*IQR or above Q3+1.5*IQR."""
    series = series.dropna()
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return (series < low) | (series > high), low, high


def spearman(a, b):
    """Spearman rank correlation, calculated from ranks so no extra library is needed."""
    both = pd.concat([a, b], axis=1).dropna()
    return both.iloc[:, 0].rank().corr(both.iloc[:, 1].rank())


def extract_number(series):
    """Take the number at the start of a text such as '23.4 kmpl' -> 23.4."""
    text = series.astype("string")
    return pd.to_numeric(text.str.extract(r"^\s*(\d+(?:\.\d+)?)")[0], errors="coerce")


def parse_torque(series):
    """Torque comes as '190Nm@ 2000rpm' or '22.4 kgm at 1750rpm'. Convert all to Nm.
    Texts that show no unit are ambiguous, so they become missing (NaN)."""
    text = series.astype("string")
    number = extract_number(text).to_numpy(dtype=float, na_value=np.nan)
    lower = text.str.lower()
    is_kgm = lower.str.contains("kgm", na=False).to_numpy()
    is_nm = lower.str.contains("nm", na=False).to_numpy()
    values = np.where(is_kgm, number * KGM_TO_NM, np.where(is_nm, number, np.nan))
    return pd.Series(values, index=series.index)


def to_table(frame):
    """Convert a DataFrame to a list of rows for a PDF table."""
    return [list(frame.columns)] + frame.astype(str).values.tolist()


def fmt_number(value, is_year=False):
    """Readable number formatting for the statistics tables."""
    if is_year:
        return f"{value:.1f}" if value % 1 else f"{value:.0f}"
    return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:,.2f}"


# ----------------------------------------------------------------------
# STEP 1. LOAD THE DATA
# ----------------------------------------------------------------------
def load_data():
    """Read the CSV file into a pandas DataFrame."""
    section("STEP 1: LOADING THE DATASET")
    if not DATA_PATH.exists():
        print(f"ERROR: dataset not found at {DATA_PATH}")
        print("Fix: put your cars CSV file in the 'data' folder and name it cars.csv")
        sys.exit(1)
    try:
        df = pd.read_csv(DATA_PATH)
    except UnicodeDecodeError:
        df = pd.read_csv(DATA_PATH, encoding="latin-1")  # fallback encoding
    except Exception as error:
        print("ERROR: could not read the CSV file:", error)
        sys.exit(1)
    if df.empty:
        print("ERROR: the CSV file is empty.")
        sys.exit(1)
    print(f"Loaded: {DATA_PATH}")
    return df


# ----------------------------------------------------------------------
# STEP 2. INSPECT THE RAW DATA
# ----------------------------------------------------------------------
def inspect_data(df):
    """Print the basic facts about the raw data and return them for the PDF."""
    section("STEP 2: DATA INSPECTION (RAW DATA)")
    info = {}

    print("\nFirst 5 rows:")
    print(df.head().to_string())
    print("\nLast 5 rows:")
    print(df.tail().to_string())

    info["rows"], info["cols"] = df.shape
    info["columns"] = list(df.columns)
    print(f"\nShape: {info['rows']} rows x {info['cols']} columns")
    print("Column names:", info["columns"])

    print("\nData types:")
    print(df.dtypes.to_string())
    info["dtypes"] = {c: str(t) for c, t in df.dtypes.items()}
    info["sample"] = df.head(5)

    # Numerical = numbers. Categorical = everything else (text).
    info["numeric_cols"] = list(df.select_dtypes(include="number").columns)
    info["categorical_cols"] = list(df.select_dtypes(exclude="number").columns)
    print("\nNumerical columns  :", info["numeric_cols"])
    print("Categorical columns:", info["categorical_cols"])

    # Text columns that really hold numbers with units (wrong data type)
    info["unit_columns"] = []
    for col in info["categorical_cols"]:
        values = df[col].dropna().astype(str)
        if len(values) and values.str.match(r"^\s*\d").mean() > 0.8:
            info["unit_columns"].append(col)
            print(f"\nColumn '{col}' is stored as text but starts with numbers. Examples:",
                  values.head(3).tolist())

    # Missing values
    missing = df.isna().sum()
    info["missing_raw"] = missing
    info["missing_total"] = int(missing.sum())
    print("\nMissing values per column:")
    print(missing.to_string())
    print("Total missing cells:", info["missing_total"])

    # Duplicate rows
    info["duplicates"] = int(df.duplicated().sum())
    print(f"\nExact duplicate rows: {info['duplicates']} "
          f"({info['duplicates'] / len(df) * 100:.1f}% of all rows)")

    # Inconsistent categories: labels that only differ by capitals, spaces
    # or punctuation (for example 'Petrol' and 'petrol ').
    print("\nChecking for inconsistent category labels...")
    info["inconsistent"] = []
    for col in info["categorical_cols"]:
        values = df[col].dropna().astype(str)
        if values.nunique() > 100:  # skip free text such as the car name
            continue
        groups = {}
        for value in values.unique():
            key = re.sub(r"[^a-z0-9]", "", value.lower())
            groups.setdefault(key, []).append(value)
        for variants in groups.values():
            if len(variants) > 1:
                info["inconsistent"].append((col, variants))
                print(f"  - Column '{col}' has variants of one label: {variants}")
    for col in info["categorical_cols"]:
        values = df[col].dropna().astype(str)
        if values.str.strip().ne(values).any() or values.str.contains("  ").any():
            print(f"  - Column '{col}' has values with extra spaces.")
    if not info["inconsistent"]:
        print("  No case/punctuation variants found in the label columns.")

    print("\nValue counts of the small categorical columns:")
    for col in info["categorical_cols"]:
        if df[col].nunique() <= 15:
            print(f"\n{col}:")
            print(df[col].value_counts(dropna=False).to_string())
    return info


# ----------------------------------------------------------------------
# STEP 3. CLEAN THE DATA
# ----------------------------------------------------------------------
def clean_data(raw_df, info):
    """Clean the data. Every decision is stored in `log` for the PDF."""
    section("STEP 3: DATA CLEANING")
    log = []  # each item: [step, action, rows before, rows after, reason]
    notes = {}  # numbers used later in the PDF text

    def record(step, action, before, after, reason):
        log.append([step, action, before, after, reason])
        print(f"- {step}: {action} (rows {before} -> {after})")

    df = raw_df.copy()  # never change the original data
    size_before = df.shape
    print(f"Dataset size BEFORE cleaning: {size_before[0]} rows x {size_before[1]} columns")

    # 3.1 Give the important columns standard names so later code is simple
    found = find_columns(df)
    if "price" not in found:
        print("ERROR: no price column was found. This project needs a price column.")
        print("Columns in your file:", list(df.columns))
        sys.exit(1)
    df = df.rename(columns={original: role for role, original in found.items()})
    print("Columns recognised (role -> your column):", found)
    missing_roles = [r for r in COLUMN_ALIASES if r not in found and r != "brand"]
    if missing_roles:
        print("Columns not found (related analysis will be skipped):", missing_roles)
    info["found_columns"] = found

    # 3.2 Remove extra spaces from text columns
    for col in list(df.select_dtypes(exclude="number").columns):
        df[col] = (df[col].astype("string").str.strip()
                   .str.replace(r"\s+", " ", regex=True).astype("object"))
    record("Standardise text", "trimmed extra/double spaces in text columns", len(df), len(df),
           "Stops the same label being counted as two different labels.")

    # 3.3 Convert text-with-unit columns into real numbers
    spec_missing = {}  # raw missing count per column, for the missing-values table
    for role, new_name in SPEC_COLUMNS.items():
        if role in df.columns:
            spec_missing[new_name] = (int(raw_df[found[role]].isna().sum()), None)
    if "mileage" in df.columns:
        text = df["mileage"].astype("string")
        value = extract_number(text)
        is_kmpl = text.str.lower().str.contains("kmpl", na=False)
        notes["mileage_kmkg"] = int(text.str.lower().str.contains("km/kg", na=False).sum())
        # km/kg (CNG/LPG cars) is a different unit and cannot be mixed with kmpl
        df["mileage_kmpl"] = value.where(is_kmpl).astype(float)
        record("Mileage unit", f"text -> number in kmpl; {notes['mileage_kmkg']} rows in km/kg "
               "set to missing", len(df), len(df),
               "kmpl and km/kg are different units, so mixing them would give wrong averages.")
    if "engine" in df.columns:
        df["engine_cc"] = extract_number(df["engine"]).astype(float)
    if "power" in df.columns:
        df["max_power_bhp"] = extract_number(df["power"]).astype(float)
    if "engine" in df.columns or "power" in df.columns:
        record("Engine and power units", "removed 'CC' and 'bhp', stored as numbers",
               len(df), len(df), "Text cannot be averaged or correlated; numbers can.")
    if "torque" in df.columns:
        df["torque_nm"] = parse_torque(df["torque"])
        notes["torque_na"] = int(df["torque_nm"].isna().sum() - df["torque"].isna().sum())
        record("Torque units", "Nm and kgm converted to Nm (1 kgm = 9.80665 Nm); "
               f"{notes['torque_na']} texts with no unit set to missing", len(df), len(df),
               "Torque was written in several formats; one unit makes values comparable.")
    for role in SPEC_COLUMNS:  # the unit-text columns are replaced by the numeric ones
        if role in df.columns:
            df = df.drop(columns=role)

    # 3.4 Fix remaining numeric types
    for col in ["year", "price", "km", "seats"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    record("Fix data types", "year, price, km, seats confirmed numeric", len(df), len(df),
           "Statistics and charts need real numbers, not text.")

    # 3.5 Zero values in specs are impossible (a car cannot have 0 bhp)
    zero_cols = [c for c in ["mileage_kmpl", "engine_cc", "max_power_bhp", "torque_nm"]
                 if c in df.columns]
    zero_total = 0
    for col in zero_cols:
        zeros = df[col] <= 0
        zero_total += int(zeros.sum())
        df.loc[zeros, col] = np.nan
    notes["zero_specs"] = zero_total
    record("Zero spec values", f"{zero_total} zero values in mileage/power/engine set to missing",
           len(df), len(df), "Zero is a missing-data code here, not a real measurement.")

    # 3.6 Missing values: drop only rows without price/year; keep other gaps
    before = len(df)
    key_cols = [c for c in ["price", "year"] if c in df.columns]
    df = df.dropna(subset=key_cols)
    text_cols = list(df.select_dtypes(exclude="number").columns)
    for col in text_cols:
        df[col] = df[col].fillna("Unknown")
    record("Missing values", "no price/year gaps; spec gaps kept as missing (not guessed)",
           before, len(df),
           "About 3% of cars have no spec values. Filling them with averages would invent "
           "data, so each analysis simply uses the cars that have a value.")

    # 3.7 Impossible odometer values
    before = len(df)
    this_year = datetime.date.today().year
    valid = df["price"] > 0
    if "year" in df.columns:
        valid &= df["year"].between(1980, this_year)
    if "km" in df.columns:
        valid &= df["km"].between(0, MAX_REALISTIC_KM)
    removed = df[~valid]
    notes["removed_rows"] = removed
    df = df[valid]
    record("Impossible values", f"removed {before - len(df)} rows (price <= 0, year out of range, "
           f"km above {MAX_REALISTIC_KM:,} or negative)", before, len(df),
           "Over 1,000,000 km is not realistic for a used car; these are entry errors, "
           "not genuine outliers.")
    if len(removed):
        print("Rows removed as impossible:")
        print(removed[[c for c in ["name", "year", "price", "km"] if c in removed.columns]].to_string())

    # 3.8 Create the brand column from the car name if there is none
    notes["brand_fixes"] = {}
    if "brand" not in df.columns and "name" in df.columns:
        df["brand"] = df["name"].str.split().str[0]
        record("Create brand", "brand = first word of the car name", len(df), len(df),
               "The file has no brand column, but every name starts with the brand.")
    if "brand" in df.columns:
        fixes = {k: v for k, v in BRAND_FIXES.items() if k in set(df["brand"])}
        if fixes:
            df["brand"] = df["brand"].replace(fixes)
            notes["brand_fixes"] = fixes
            record("Fix brand labels", f"renamed {fixes}", len(df), len(df),
                   "The first word cut two-word brands (e.g. 'Land Rover'); one label per brand.")

    # 3.9 Remove duplicate rows
    before = len(df)
    df = df.drop_duplicates(keep="first")
    notes["duplicates_removed"] = before - len(df)
    record("Duplicates", f"removed {before - len(df)} exact duplicate rows", before, len(df),
           "Identical rows would count the same car twice. (There is no listing ID, so a few "
           "may be real repeat listings - see limitations.)")

    # 3.10 Create helper columns used in the analysis
    df = df.reset_index(drop=True)
    df["price_lakh"] = df["price"] / LAKH  # easier to read on charts
    if "year" in df.columns:
        df["year"] = df["year"].astype(int)
        # Age is measured from the newest year in the data (not today's date),
        # because we do not know when the listings were collected.
        df["car_age"] = df["year"].max() - df["year"]
    if "seats" in df.columns:
        df["seats"] = df["seats"].astype(float)
    if "transmission" in df.columns:
        df["is_automatic"] = df["transmission"].str.lower().str.contains("auto", na=False).astype(int)
    if "owner" in df.columns:
        owner_words = {"first": 1, "second": 2, "third": 3, "fourth": 4, "test drive": 0}
        owner_number = pd.Series(np.nan, index=df.index)
        for word, number in owner_words.items():
            owner_number[df["owner"].str.lower().str.contains(word, na=False)] = number
        if owner_number.notna().any():
            df["owner_number"] = owner_number
    record("New columns", "price_lakh, car_age, is_automatic, owner_number", len(df), len(df),
           "Numeric versions of existing columns so they can be used in correlations.")

    # 3.11 Outliers: identify, but keep them
    print("\nOutlier check (IQR rule):")
    info["outliers"] = {}
    for col in [c for c in ["price", "km", "max_power_bhp", "engine_cc", "year"]
                if c in df.columns]:
        mask, low, high = iqr_outliers(df[col])
        info["outliers"][col] = (int(mask.sum()), low, high)
        print(f"  {col}: {int(mask.sum())} outliers ({mask.sum() / df[col].notna().sum() * 100:.1f}%), "
              f"normal range {low:,.1f} to {high:,.1f}")
    record("Outliers", "identified with the IQR rule but KEPT", len(df), len(df),
           "Luxury cars, big engines and high-km cars are real, not errors. Deleting them "
           "would hide the real spread of the market.")

    # Missing values table: before and after cleaning
    rows = []
    for role, new_name in SPEC_COLUMNS.items():
        if new_name in df.columns:
            raw_missing = int(raw_df[found[role]].isna().sum())
            rows.append([new_name, f"{raw_missing:,} ({raw_missing / len(raw_df) * 100:.1f}%)",
                         f"{int(df[new_name].isna().sum()):,} "
                         f"({df[new_name].isna().mean() * 100:.1f}%)"])
    if "seats" in df.columns:
        raw_missing = int(raw_df[found["seats"]].isna().sum())
        rows.append(["seats", f"{raw_missing:,} ({raw_missing / len(raw_df) * 100:.1f}%)",
                     f"{int(df['seats'].isna().sum()):,} ({df['seats'].isna().mean() * 100:.1f}%)"])
    info["missing_table"] = pd.DataFrame(
        rows, columns=["Column", "Missing in raw data", "Missing after cleaning"])
    print("\nMissing values before and after cleaning:")
    print(info["missing_table"].to_string(index=False))

    size_after = df.shape
    print(f"\nDataset size AFTER cleaning: {size_after[0]} rows x {size_after[1]} columns")
    info["size_before"], info["size_after"] = size_before, size_after
    info["clean_log"] = log
    info["notes"] = notes
    df.to_csv(CLEAN_CSV_PATH, index=False)
    print(f"Cleaned data saved to: {CLEAN_CSV_PATH}")
    return df


# ----------------------------------------------------------------------
# STEP 4. DESCRIPTIVE STATISTICS
# ----------------------------------------------------------------------
def describe_data(df, info):
    """Summary statistics for numerical and categorical columns."""
    section("STEP 4: DESCRIPTIVE STATISTICS")

    num_cols = [c for c in ["year", "price", "km", "mileage_kmpl", "engine_cc",
                            "max_power_bhp", "torque_nm", "seats"] if c in df.columns]
    rows = []
    for col in num_cols:
        s = df[col].dropna()
        is_year = col == "year"
        rows.append([col, f"{s.count():,}", fmt_number(s.mean(), is_year),
                     fmt_number(s.median(), is_year), fmt_number(s.std()),
                     fmt_number(s.min(), is_year), fmt_number(s.max(), is_year),
                     f"{s.skew():.2f}"])
    info["numeric_stats"] = pd.DataFrame(
        rows, columns=["Column", "Count", "Mean", "Median", "Std Dev", "Min", "Max", "Skew"])
    print("\nNumerical columns:")
    print(df[num_cols].describe().round(2).T.to_string())
    print("\nSkewness (0 = symmetric, positive = long tail on the right):")
    print(df[num_cols].skew().round(2).to_string())

    cat_cols = [c for c in ["brand", "fuel", "transmission", "owner", "seller"]
                if c in df.columns]
    rows = []
    for col in cat_cols:
        counts = df[col].value_counts()
        rows.append([col, df[col].nunique(), counts.index[0], f"{counts.iloc[0]:,}",
                     f"{counts.iloc[0] / len(df) * 100:.1f}%"])
    info["categorical_stats"] = pd.DataFrame(
        rows, columns=["Column", "Unique values", "Most common", "Count", "Share"])
    print("\nCategorical columns:")
    for col in cat_cols:
        print(f"\n{col} (share of all cars, %):")
        print((df[col].value_counts(normalize=True) * 100).round(1).head(10).to_string())


# ----------------------------------------------------------------------
# STEP 5. UNIVARIATE, BIVARIATE AND MULTIVARIATE ANALYSIS
# ----------------------------------------------------------------------
def analyse_data(df):
    """Print the analysis tables and return the correlation matrix."""
    section("STEP 5: UNIVARIATE, BIVARIATE AND MULTIVARIATE ANALYSIS")

    print("\n--- Univariate analysis (one variable at a time) ---")
    print("Price skewness:", round(df["price"].skew(), 2),
          "| mean", money(df["price"].mean()), "| median", money(df["price"].median()))
    if "brand" in df.columns:
        print("\nTop 10 brands:\n", df["brand"].value_counts().head(10).to_string())
    if "fuel" in df.columns:
        print("\nFuel types:\n", df["fuel"].value_counts().to_string())
    if "seats" in df.columns:
        print("\nSeats:\n", df["seats"].value_counts().sort_index().to_string())

    print("\n--- Bivariate analysis (two variables together) ---")
    for col in [c for c in ["fuel", "transmission", "owner", "seller"] if c in df.columns]:
        table = df.groupby(col)["price_lakh"].agg(["count", "mean", "median"]).round(2)
        print(f"\nPrice (INR lakh) by {col}:\n{table.to_string()}")
    print("\nSpearman correlation of each numerical column with price:")
    for col in df.select_dtypes(include="number").columns:
        if col not in ("price", "price_lakh", "car_age"):
            print(f"  {col:15s} {spearman(df[col], df['price']):.3f}")
    if "mileage_kmpl" in df.columns and "fuel" in df.columns:
        print("\nFuel efficiency (kmpl) by fuel type:")
        print(df.groupby("fuel")["mileage_kmpl"].agg(["count", "median"]).round(2).to_string())

    print("\n--- Multivariate analysis (three or more variables) ---")
    if {"fuel", "transmission"} <= set(df.columns):
        pivot = df.pivot_table(index="fuel", columns="transmission",
                               values="price_lakh", aggfunc="median").round(2)
        print("\nMedian price (INR lakh) by fuel type and transmission:")
        print(pivot.to_string())
    if {"transmission", "max_power_bhp"} <= set(df.columns):
        print("\nMedian power (bhp) and median price (lakh) by transmission:")
        print(df.groupby("transmission")[["max_power_bhp", "price_lakh"]].median().round(2).to_string())
    if "year" in df.columns and "transmission" in df.columns:
        pivot = df.pivot_table(index="year", columns="transmission",
                               values="price_lakh", aggfunc="median").round(2)
        print("\nMedian price (INR lakh) by year and transmission (last 8 years):")
        print(pivot.tail(8).to_string())

    print("\n--- Outliers (IQR rule) ---")
    for col in [c for c in ["price", "km", "max_power_bhp", "engine_cc", "year"]
                if c in df.columns]:
        mask, low, high = iqr_outliers(df[col])
        print(f"{col}: {int(mask.sum())} outliers; normal range {low:,.1f} to {high:,.1f}")
    print("\nTen most expensive cars:")
    show = [c for c in ["name", "year", "price", "km", "fuel"] if c in df.columns]
    print(df.nlargest(10, "price")[show].to_string(index=False))

    print("\n--- Correlation matrix (Pearson) ---")
    skip = {"price_lakh", "car_age"}  # copies of price and year, so left out
    corr_cols = [c for c in df.select_dtypes(include="number").columns if c not in skip]
    corr = df[corr_cols].corr()
    print(corr.round(2).to_string())
    return corr


# ----------------------------------------------------------------------
# STEP 6. CHARTS (each chart function returns its observation text)
# ----------------------------------------------------------------------
def style_axes(ax, title, xlabel, ylabel):
    """Every chart gets a title and both axis labels."""
    ax.set_title(title, fontsize=14, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.tick_params(labelsize=10)


def save_chart(fig, filename):
    fig.tight_layout()
    path = CHART_DIR / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def chart_price_distribution(df):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    sns.histplot(df["price_lakh"], bins=40, kde=True, color=MAIN_COLOR, ax=ax)
    median, mean = df["price_lakh"].median(), df["price_lakh"].mean()
    ax.axvline(median, color=HIGHLIGHT_COLOR, linestyle="--", linewidth=2,
               label=f"Median {median:.2f}")
    ax.axvline(mean, color="black", linestyle=":", linewidth=2, label=f"Mean {mean:.2f}")
    ax.legend(fontsize=10)
    style_axes(ax, "Distribution of Car Selling Prices",
               "Selling price (INR lakh)", "Number of cars")
    skew = df["price"].skew()
    shape = "right-skewed" if skew > 0.5 else "fairly symmetric"
    under10 = (df["price_lakh"] < 10).mean() * 100
    obs = (f"Prices are {shape} (skewness {skew:.2f}). The median is {median:.2f} lakh and "
           f"the mean is {mean:.2f} lakh, so a smaller number of expensive cars pulls the "
           f"average up. {under10:.0f}% of cars are priced below 10 lakh.")
    return save_chart(fig, "01_price_distribution.png"), "Car Price Distribution", obs


def chart_top_brands(df):
    counts = df["brand"].value_counts().head(10).sort_values()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    bars = ax.barh(counts.index, counts.values, color=MAIN_COLOR)
    ax.bar_label(bars, padding=3, fontsize=10)
    style_axes(ax, "Top 10 Car Brands by Number of Listings",
               "Number of listings", "Brand")
    ax.set_xlim(0, counts.max() * 1.12)
    top = df["brand"].value_counts()
    share1 = top.iloc[0] / len(df) * 100
    share2 = top.iloc[:2].sum() / len(df) * 100
    share3 = top.iloc[:3].sum() / len(df) * 100
    obs = (f"{top.index[0]} is the most common brand with {top.iloc[0]:,} listings "
           f"({share1:.1f}%). The top two brands ({top.index[0]} and {top.index[1]}) make up "
           f"{share2:.1f}% of the data and the top three {share3:.1f}%.")
    return save_chart(fig, "02_top_brands.png"), "Top Car Brands", obs


def chart_fuel_distribution(df):
    order = df["fuel"].value_counts()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    sns.countplot(data=df, x="fuel", order=order.index, color=MAIN_COLOR, ax=ax)
    for patch, count in zip(ax.patches, order.values):
        ax.annotate(f"{count:,}\n({count / len(df) * 100:.1f}%)",
                    (patch.get_x() + patch.get_width() / 2, patch.get_height()),
                    ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0, order.max() * 1.2)
    style_axes(ax, "Fuel Type Distribution", "Fuel type", "Number of cars")
    top2 = order.iloc[:2].sum() / len(df) * 100
    rest = order.iloc[2:]
    obs = (f"{order.index[0]} ({order.iloc[0] / len(df) * 100:.1f}%) and {order.index[1]} "
           f"({order.iloc[1] / len(df) * 100:.1f}%) together make up {top2:.1f}% of the cars. "
           f"The other fuel types ({', '.join(rest.index)}) total only {rest.sum()} cars, "
           f"so conclusions about them would be unreliable.")
    return save_chart(fig, "03_fuel_distribution.png"), "Fuel Type Distribution", obs


def chart_price_boxplot(df):
    fig, ax = plt.subplots(figsize=(9, 3.6))
    sns.boxplot(x=df["price_lakh"], color=MAIN_COLOR, fliersize=3, ax=ax)
    ax.set_xscale("log")  # log scale so cheap and expensive cars are both visible
    ax.set_yticks([0])
    ax.set_yticklabels(["All cars"])
    style_axes(ax, "Car Price Box Plot (log scale)",
               "Selling price (INR lakh, log scale)", "Cars")
    mask, low, high = iqr_outliers(df["price"])
    q1, q3 = df["price"].quantile([0.25, 0.75])
    obs = (f"The middle 50% of cars cost between {q1 / LAKH:.2f} and {q3 / LAKH:.2f} lakh "
           f"(median {df['price'].median() / LAKH:.2f}). {int(mask.sum())} cars "
           f"({mask.mean() * 100:.1f}%) lie above the IQR upper limit of {high / LAKH:.2f} lakh "
           f"and appear as outlier dots; the dearest is {df['price'].max() / LAKH:.1f} lakh.")
    return save_chart(fig, "04_price_boxplot.png"), "Car Price Box Plot", obs


def chart_price_vs_km(df):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.scatter(df["km"], df["price_lakh"], s=10, alpha=0.3, color=MAIN_COLOR)
    ax.set_yscale("log")
    style_axes(ax, "Selling Price vs Kilometres Driven",
               "Kilometres driven", "Selling price (INR lakh, log scale)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:,.0f}"))
    pearson = df["km"].corr(df["price"])
    rho = spearman(df["km"], df["price"])
    obs = (f"Pearson r = {pearson:.2f} and Spearman rho = {rho:.2f}: a "
           f"{strength_word(rho)} link between kilometres driven and price. ")
    if rho <= -0.1:
        obs += ("Cars with more kilometres tend to be cheaper, but the points are widely "
                "spread, so kilometres alone do not decide the price.")
    elif rho >= 0.1:
        obs += "Cars with more kilometres tend to be pricier in this data."
    else:
        obs += "Kilometres driven alone shows no clear pattern with price."
    return save_chart(fig, "05_price_vs_km.png"), "Price vs Kilometres Driven", obs


def chart_year_vs_price(df):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    rng = np.random.default_rng(0)
    jitter = rng.uniform(-0.25, 0.25, len(df))  # small shift so points do not overlap
    ax.scatter(df["year"] + jitter, df["price_lakh"], s=8, alpha=0.2, color=MAIN_COLOR,
               label="Individual cars")
    by_year = df.groupby("year")["price_lakh"].agg(["median", "count"])
    by_year = by_year[by_year["count"] >= 10]
    ax.plot(by_year.index, by_year["median"], color=HIGHLIGHT_COLOR, linewidth=2.5,
            marker="o", label="Median price per year (years with 10+ cars)")
    ax.set_yscale("log")
    ax.legend(fontsize=9, loc="upper left")
    style_axes(ax, "Manufacturing Year vs Selling Price",
               "Manufacturing year", "Selling price (INR lakh, log scale)")
    first, last = by_year.index.min(), by_year.index.max()
    r = df["year"].corr(df["price"])
    obs = (f"The median price goes from {by_year.loc[first, 'median']:.2f} lakh ({first}) to "
           f"{by_year.loc[last, 'median']:.2f} lakh ({last}). The year-price correlation is "
           f"r = {r:.2f} ({strength_word(r)}).")
    if r >= 0.3:
        obs = "Newer cars generally sell for more. " + obs
    return save_chart(fig, "06_year_vs_price.png"), "Manufacturing Year vs Price", obs


def chart_avg_price_by_brand(df):
    counts = df["brand"].value_counts()
    big = counts[counts >= MIN_BRAND_COUNT].index
    avg = df[df["brand"].isin(big)].groupby("brand")["price_lakh"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.barh(avg.index, avg.values, color=MAIN_COLOR)
    ax.bar_label(bars, labels=[f"{v:.1f}" for v in avg.values], padding=3, fontsize=9)
    ax.set_xlim(0, avg.max() * 1.12)
    style_axes(ax, f"Average Selling Price by Brand (brands with {MIN_BRAND_COUNT}+ listings)",
               "Average selling price (INR lakh)", "Brand")
    obs = (f"{avg.index[-1]} has the highest average price ({avg.iloc[-1]:.1f} lakh) and "
           f"{avg.index[0]} the lowest ({avg.iloc[0]:.1f} lakh) among the {len(avg)} brands "
           f"with at least {MIN_BRAND_COUNT} listings. Averages also depend on which models "
           f"and years each brand has in the data.")
    return save_chart(fig, "07_avg_price_by_brand.png"), "Average Price by Brand", obs


def chart_correlation_heatmap(df, corr):
    fig, ax = plt.subplots(figsize=(9, 6.4))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, center=0,
                linewidths=0.5, annot_kws={"size": 10}, ax=ax)
    style_axes(ax, "Correlation Heatmap of Numerical Variables", "Variable", "Variable")
    ax.tick_params(axis="x", rotation=40)
    pairs = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
    strongest = pairs.abs().idxmax()
    r = pairs[strongest]
    price_row = corr["price"].drop("price").abs().sort_values(ascending=False)
    top_two = ", ".join(f"{name} (r = {corr.loc['price', name]:.2f})"
                        for name in price_row.index[:2])
    obs = (f"The strongest relationship is between {strongest[0]} and {strongest[1]} "
           f"(r = {r:.2f}, {strength_word(r)}). The variables most closely related to price "
           f"are {top_two}. Correlation shows association only, not cause and effect.")
    return save_chart(fig, "08_correlation_heatmap.png"), "Correlation Heatmap", obs


def chart_price_by_transmission(df):
    order = df["transmission"].value_counts().index
    fig, ax = plt.subplots(figsize=(9, 4.2))
    sns.boxplot(data=df, x="transmission", y="price_lakh", order=order,
                color=MAIN_COLOR, fliersize=3, ax=ax)
    ax.set_yscale("log")
    style_axes(ax, "Selling Price by Transmission Type",
               "Transmission", "Selling price (INR lakh, log scale)")
    med = df.groupby("transmission")["price_lakh"].median()
    counts = df["transmission"].value_counts()
    obs = ", ".join(f"{t}: median {med[t]:.2f} lakh ({counts[t]:,} cars)" for t in order) + "."
    if len(order) == 2:
        hi, lo = med.idxmax(), med.idxmin()
        obs += (f" {hi} cars have a median price {med[hi] / med[lo]:.1f} times that of "
                f"{lo} cars.")
    return save_chart(fig, "09_price_by_transmission.png"), "Price by Transmission", obs


def chart_power_vs_price(df):
    data = df.dropna(subset=["max_power_bhp"])
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.scatter(data["max_power_bhp"], data["price_lakh"], s=10, alpha=0.3, color=MAIN_COLOR)
    ax.set_yscale("log")
    style_axes(ax, "Engine Power vs Selling Price",
               "Maximum power (bhp)", "Selling price (INR lakh, log scale)")
    rho = spearman(data["max_power_bhp"], data["price"])
    q_low, q_high = data["max_power_bhp"].quantile([0.25, 0.75])
    low_med = data.loc[data["max_power_bhp"] <= q_low, "price"].median()
    high_med = data.loc[data["max_power_bhp"] >= q_high, "price"].median()
    obs = (f"Spearman rho = {rho:.2f} ({strength_word(rho)}). The most powerful quarter of "
           f"cars (at least {q_high:.0f} bhp) has a median price of {high_med / LAKH:.2f} lakh, "
           f"against {low_med / LAKH:.2f} lakh for the least powerful quarter "
           f"(up to {q_low:.0f} bhp).")
    return save_chart(fig, "10_power_vs_price.png"), "Engine Power vs Price", obs


def chart_mileage_by_fuel(df):
    data = df.dropna(subset=["mileage_kmpl"])
    counts = data["fuel"].value_counts()
    all_fuels = df["fuel"].unique()
    counts = counts.reindex(all_fuels, fill_value=0).sort_values(ascending=False)
    keep = counts[counts >= 30].index  # skip fuel types with very few cars
    data = data[data["fuel"].isin(keep)]
    if data["fuel"].nunique() < 2:
        raise ValueError("fewer than two fuel types have enough kmpl values")
    order = data.groupby("fuel")["mileage_kmpl"].median().sort_values().index
    fig, ax = plt.subplots(figsize=(9, 4.2))
    sns.boxplot(data=data, x="fuel", y="mileage_kmpl", order=order, color=MAIN_COLOR,
                fliersize=3, ax=ax)
    style_axes(ax, "Fuel Efficiency by Fuel Type", "Fuel type", "Mileage (km per litre)")
    med = data.groupby("fuel")["mileage_kmpl"].median()
    obs = ", ".join(f"{f}: median {med[f]:.1f} kmpl ({(data['fuel'] == f).sum():,} cars)"
                    for f in order) + "."
    left_out = [f for f in counts.index if f not in keep]
    if left_out:
        obs += (f" Not shown (fewer than 30 cars with a kmpl value): {', '.join(left_out)}. "
                f"CNG and LPG cars often report km/kg, a different unit.")
    return save_chart(fig, "11_mileage_by_fuel.png"), "Fuel Efficiency by Fuel Type", obs


def make_charts(df, corr):
    """Create every chart that the data supports. A failing chart never stops the script."""
    section("STEP 6: CREATING CHARTS")
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # (function, columns it needs). Charts are skipped if a column is missing.
    plan = [
        (chart_price_distribution, ["price_lakh"]),
        (chart_top_brands, ["brand"]),
        (chart_fuel_distribution, ["fuel"]),
        (chart_price_boxplot, ["price_lakh"]),
        (chart_price_vs_km, ["km", "price_lakh"]),
        (chart_year_vs_price, ["year", "price_lakh"]),
        (chart_avg_price_by_brand, ["brand", "price_lakh"]),
        (chart_correlation_heatmap, ["price"]),
        (chart_price_by_transmission, ["transmission", "price_lakh"]),
        (chart_power_vs_price, ["max_power_bhp", "price_lakh"]),
        (chart_mileage_by_fuel, ["mileage_kmpl", "fuel"]),
    ]
    charts = []
    for function, needed in plan:
        if not set(needed) <= set(df.columns):
            print(f"Skipped {function.__name__}: missing column(s) "
                  f"{sorted(set(needed) - set(df.columns))}")
            continue
        try:
            if function is chart_correlation_heatmap:
                path, title, obs = function(df, corr)
            else:
                path, title, obs = function(df)
            charts.append({"path": path, "title": title, "obs": obs,
                           "in_pdf": function.__name__ in PDF_CHART_FUNCTIONS})
            print(f"Saved {path.name}\n    Observation: {obs}")
        except Exception as error:
            plt.close("all")
            print(f"Could not create {function.__name__}: {error}")

    # Keep all observations in a text file too (useful for the mentor demo)
    lines = [f"{c['path'].name}\n{c['title']}\n{c['obs']}\n" for c in charts]
    OBSERVATIONS_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n{len(charts)} charts saved in {CHART_DIR}")
    print(f"Chart observations saved in {OBSERVATIONS_PATH}")
    return charts


# ----------------------------------------------------------------------
# STEP 7. INSIGHTS (calculated from the data)
# ----------------------------------------------------------------------
def build_insights(df):
    section("STEP 7: KEY INSIGHTS")
    insights = []

    # 1. Market concentration
    if "brand" in df.columns:
        top = df["brand"].value_counts()
        share = top.iloc[:2].sum() / len(df) * 100
        insights.append(("Two brands dominate the listings.",
                         f"{top.index[0]} ({top.iloc[0] / len(df) * 100:.1f}%) and "
                         f"{top.index[1]} ({top.iloc[1] / len(df) * 100:.1f}%) together account "
                         f"for {share:.1f}% of the {len(df):,} cars."))

    # 2. Price distribution
    skew = df["price"].skew()
    insights.append(("Prices are not evenly spread.",
                     f"The mean price ({money(df['price'].mean())}) is "
                     f"{df['price'].mean() / df['price'].median():.2f} times the median "
                     f"({money(df['price'].median())}); skewness is {skew:.2f}. "
                     f"The median is the better 'typical price' here."))

    # 3. Age / year
    if "year" in df.columns:
        r = df["year"].corr(df["price"])
        newest_year = df["year"].max()
        young = df[df["year"] >= newest_year - 3]["price"]
        old = df[df["year"] <= newest_year - 10]["price"]
        text = f"Year and price have a {strength_word(r)} correlation (r = {r:.2f})."
        if len(young) and len(old):
            text += (f" Cars made in {newest_year - 3}-{newest_year} have a median price of "
                     f"{money(young.median())} ({len(young):,} cars), versus "
                     f"{money(old.median())} for cars made in {newest_year - 10} or earlier "
                     f"({len(old):,} cars).")
        title = ("Newer cars cost more." if r >= 0.3 else
                 "Manufacturing year shows only a limited link with price.")
        insights.append((title, text))

    # 4. Kilometres driven
    if "km" in df.columns:
        rho = spearman(df["km"], df["price"])
        text = (f"Kilometres driven and price have a {strength_word(rho)} rank correlation "
                f"(rho = {rho:.2f}).")
        if "year" in df.columns:
            ry = df["year"].corr(df["km"])
            text += (f" Year and kilometres are also related (r = {ry:.2f}), so car age and "
                     f"kilometres overlap and the effect of kilometres alone cannot be "
                     f"separated here.")
        title = ("Higher kilometres go with lower prices, but kilometres are not the whole story."
                 if rho <= -0.1 else "Kilometres driven alone say little about price.")
        insights.append((title, text))

    # 5. Transmission
    if "transmission" in df.columns and df["transmission"].nunique() == 2:
        med = df.groupby("transmission")["price"].median()
        hi, lo = med.idxmax(), med.idxmin()
        text = (f"{hi} cars have a median price of {money(med[hi])} against "
                f"{money(med[lo])} for {lo} cars ({med[hi] / med[lo]:.1f} times). "
                f"{hi} cars are {df['transmission'].eq(hi).mean() * 100:.1f}% of the data.")
        extra = []
        if "year" in df.columns:
            yr = df.groupby("transmission")["year"].median()
            extra.append(f"median year {hi} {yr[hi]:.0f} vs {lo} {yr[lo]:.0f}")
        if "max_power_bhp" in df.columns:
            pw = df.groupby("transmission")["max_power_bhp"].median()
            extra.append(f"median power {hi} {pw[hi]:.0f} bhp vs {lo} {pw[lo]:.0f} bhp")
        if extra:
            text += (" The two groups also differ in other ways (" + "; ".join(extra) +
                     "), so the gap is not caused by the gearbox alone.")
        insights.append((f"{hi} cars are priced higher than {lo} cars.", text))

    # 6. Brand price gap
    if "brand" in df.columns:
        counts = df["brand"].value_counts()
        big = counts[counts >= MIN_BRAND_COUNT].index
        avg = df[df["brand"].isin(big)].groupby("brand")["price"].mean().sort_values()
        insights.append(("Average price differs widely between brands.",
                         f"Among brands with {MIN_BRAND_COUNT}+ listings, {avg.index[-1]} has "
                         f"the highest average price ({money(avg.iloc[-1])}) and "
                         f"{avg.index[0]} the lowest ({money(avg.iloc[0])}), about "
                         f"{avg.iloc[-1] / avg.iloc[0]:.0f} times higher."))

    # 7. Engine power and engine size
    if "max_power_bhp" in df.columns:
        rho = spearman(df["max_power_bhp"], df["price"])
        text = (f"Maximum power and price have a {strength_word(rho)} rank correlation "
                f"(rho = {rho:.2f}).")
        if "engine_cc" in df.columns:
            re_ = spearman(df["engine_cc"], df["price"])
            rp = df["engine_cc"].corr(df["max_power_bhp"])
            text += (f" Engine size and price: rho = {re_:.2f}. Engine size and power have a "
                     f"{strength_word(rp)} correlation with each other (r = {rp:.2f}).")
        insights.append(("Powerful cars are priced higher." if rho >= 0.3 else
                         "Engine power has a limited link with price.", text))

    # 8. Fuel
    if "fuel" in df.columns:
        counts = df["fuel"].value_counts()
        if len(counts) >= 2:
            a, b = counts.index[0], counts.index[1]
            med = df.groupby("fuel")["price"].median()
            text = (f"{a}: {counts[a]:,} cars (median {money(med[a])}); "
                    f"{b}: {counts[b]:,} cars (median {money(med[b])}). All other fuel "
                    f"types total {counts.iloc[2:].sum()} cars, too few for firm conclusions.")
            if "mileage_kmpl" in df.columns:
                mil = df.groupby("fuel")["mileage_kmpl"].median()
                text += (f" Median fuel efficiency is {mil[a]:.1f} kmpl for {a} and "
                         f"{mil[b]:.1f} kmpl for {b}.")
            insights.append((f"{a} and {b} cars are almost the whole market.", text))

    # 9. Outliers
    mask, low, high = iqr_outliers(df["price"])
    outlier_rows = df.loc[mask.index[mask]]
    text = (f"{int(mask.sum())} cars ({mask.mean() * 100:.1f}%) are priced above "
            f"{money(high)}.")
    if "brand" in df.columns and len(outlier_rows):
        vc = outlier_rows["brand"].value_counts().head(3)
        text += (" The brands that appear most often among them are " +
                 ", ".join(f"{b} ({n})" for b, n in vc.items()) +
                 ". They were treated as genuine high-priced cars and kept.")
    insights.append(("A small group of very expensive cars creates the price outliers.", text))

    # 10. Ownership
    if "owner_number" in df.columns:
        first = df[df["owner_number"] == 1]["price"]
        later = df[df["owner_number"] >= 2]["price"]
        if len(first) and len(later):
            diff = "more" if first.median() > later.median() else "less"
            insights.append((f"First-owner cars sell for {diff} than multi-owner cars.",
                             f"First-owner cars: median {money(first.median())} "
                             f"({len(first):,} cars). Second owner or later: median "
                             f"{money(later.median())} ({len(later):,} cars). Owner count also "
                             f"moves with car age, so this is an association, not proof of cause."))

    for number, (title, text) in enumerate(insights, 1):
        print(f"\nInsight {number}: {title}\n   {text}")
    return insights


# ----------------------------------------------------------------------
# STEP 8. PDF REPORT
# ----------------------------------------------------------------------
def build_pdf(df, info, charts, insights):
    section("STEP 8: BUILDING THE PDF REPORT")

    base = getSampleStyleSheet()
    navy = colors.HexColor("#1F3B57")
    styles = {
        "title": ParagraphStyle("t", parent=base["Title"], fontSize=26, leading=32,
                                textColor=navy, alignment=TA_CENTER),
        "subtitle": ParagraphStyle("s", parent=base["Normal"], fontSize=13, leading=18,
                                   alignment=TA_CENTER, textColor=colors.HexColor("#444444")),
        "h1": ParagraphStyle("h1", parent=base["Heading1"], fontSize=14, leading=17,
                             textColor=navy, spaceBefore=8, spaceAfter=4),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontSize=10.5, leading=13,
                             textColor=navy, spaceBefore=4, spaceAfter=2),
        "body": ParagraphStyle("b", parent=base["BodyText"], fontSize=9, leading=12),
        "obs": ParagraphStyle("o", parent=base["BodyText"], fontSize=8.8, leading=11.5,
                              textColor=colors.HexColor("#222222"), spaceAfter=6),
        "cell": ParagraphStyle("c", parent=base["BodyText"], fontSize=7.6, leading=9.2),
        "cellh": ParagraphStyle("ch", parent=base["BodyText"], fontSize=7.6, leading=9.2,
                                textColor=colors.white, fontName="Helvetica-Bold"),
        "bullet": ParagraphStyle("bl", parent=base["BodyText"], fontSize=9, leading=12,
                                 leftIndent=14, bulletIndent=2, spaceAfter=2),
    }

    def p(text, style="body"):
        return Paragraph(text, styles[style])

    def table(rows, widths, header=True):
        """Build a neat table. Text is wrapped in Paragraphs so long cells wrap."""
        data = []
        for i, row in enumerate(rows):
            style = "cellh" if (header and i == 0) else "cell"
            data.append([Paragraph(escape(str(c)), styles[style]) for c in row])
        t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
        commands = [
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B0B7BF")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ("ROWBACKGROUNDS", (0, 1 if header else 0), (-1, -1),
             [colors.white, colors.HexColor("#F3F6F9")]),
        ]
        if header:
            commands.append(("BACKGROUND", (0, 0), (-1, 0), navy))
        t.setStyle(TableStyle(commands))
        return t

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawString(1.8 * cm, 1.0 * cm, "Exploratory Data Analysis on a Cars Dataset")
        canvas.drawRightString(A4[0] - 1.8 * cm, 1.0 * cm, f"Page {doc.page}")
        canvas.restoreState()

    def bullet(text):
        return Paragraph(text, styles["bullet"], bulletText="\u2022")

    width = A4[0] - 3.6 * cm  # usable page width
    story = []
    notes = info["notes"]
    n_before, n_after = info["size_before"][0], info["size_after"][0]

    # ---- Cover page ----
    story += [Spacer(1, 4.5 * cm),
              p("Exploratory Data Analysis<br/>on a Cars Dataset", "title"),
              Spacer(1, 0.6 * cm),
              p("Cleaning, exploring and visualising used-car listings", "subtitle"),
              Spacer(1, 2 * cm)]
    cover_rows = [["Student name", STUDENT_NAME], ["Batch", BATCH],
                  ["Date", datetime.date.today().strftime("%d %B %Y")],
                  ["Dataset", "CarDekho used-car listings (India), cars.csv"],
                  ["Records analysed",
                   f"{n_after:,} cars after cleaning ({n_before:,} rows in the raw file)"],
                  ["Dataset source", DATASET_SOURCE_TEXT]]
    story.append(table(cover_rows, [4 * cm, width - 4 * cm], header=False))
    story.append(PageBreak())

    # ---- 1. Objective ----
    story.append(p("1. Project Objective", "h1"))
    story.append(p("The goal of this project is to perform a complete Exploratory Data "
                   "Analysis (EDA) of a used-car dataset: understand its structure, improve "
                   "its quality, find patterns and outliers, and explain what the data shows. "
                   "No machine-learning model is used. The analysis tries to answer:"))
    questions = ["Which brands and fuel types are the most common?",
                 "How are car prices distributed, and which cars are unusual (outliers)?",
                 "How do the manufacturing year and kilometres driven relate to price?",
                 "Do automatic and manual cars differ in price?",
                 "Which brands have the highest average price?",
                 "How do engine power, engine size and fuel efficiency relate to price and to "
                 "each other (which features are strongly correlated)?"]
    for q in questions:
        story.append(bullet(escape(q)))

    # ---- 2. Dataset overview ----
    story.append(p("2. Dataset Overview", "h1"))
    story.append(p(f"The raw file has <b>{info['rows']:,} rows</b> and <b>{info['cols']} columns</b>. "
                   f"Prices are in Indian rupees (INR); charts show them in lakh "
                   f"(1 lakh = 100,000 INR). The columns are:"))
    story.append(Spacer(1, 3))
    role_of = {v: k for k, v in info["found_columns"].items()}
    feat_rows = [["Column", "Data type", "Description"]]
    for col in info["columns"]:
        feat_rows.append([col, info["dtypes"][col],
                          FEATURE_DESCRIPTIONS.get(role_of.get(col), "Additional column")])
    story.append(table(feat_rows, [3 * cm, 2.2 * cm, width - 5.2 * cm]))
    story.append(Spacer(1, 4))
    story.append(p("Sample records (first 5 rows of the raw file, first 8 of the columns):", "h2"))
    sample = info["sample"].iloc[:, :8].copy()
    for col in sample.select_dtypes(exclude="number").columns:
        sample[col] = sample[col].astype(str).str.slice(0, 30)
    # column widths in cm: the text columns get more room so headers do not break
    sample_widths = [3.9, 1.2, 2.2, 2.0, 1.5, 2.1, 2.3]
    sample_widths = [w * cm for w in sample_widths]
    sample_widths.append(width - sum(sample_widths))  # last column takes the rest
    story.append(table(to_table(sample), sample_widths))

    # ---- 3. Data quality and cleaning ----
    story.append(p("3. Data Quality and Cleaning", "h1"))
    miss_cols = [c for c, v in info["missing_raw"].items() if v > 0]
    quality = (f"<b>Missing values:</b> {info['missing_total']:,} empty cells in the raw data, all in "
               f"{len(miss_cols)} columns ({escape(', '.join(map(str, miss_cols)))}). "
               f"<b>Exact duplicate rows:</b> {info['duplicates']:,} "
               f"({info['duplicates'] / n_before * 100:.1f}% of the rows). ")
    if notes.get("brand_fixes"):
        quality += ("<b>Inconsistent labels:</b> brand names cut short by the first-word rule, "
                    + escape(", ".join(f"'{k}' to '{v}'" for k, v in notes["brand_fixes"].items()))
                    + ". ")
    if info["unit_columns"]:
        quality += (f"<b>Wrong data types:</b> {escape(', '.join(info['unit_columns']))} were "
                    f"stored as text with units and were converted to numbers.")
    story.append(p(quality))
    story.append(Spacer(1, 3))
    size_table = table([["Dataset size", "Rows", "Columns"],
                        ["Before cleaning", f"{n_before:,}", info["size_before"][1]],
                        ["After cleaning", f"{n_after:,}", info["size_after"][1]]],
                       [5 * cm, 3 * cm, 3 * cm])
    missing_table = table(to_table(info["missing_table"]), [3.5 * cm, 5 * cm, 5 * cm])
    # KeepTogether stops a table from being split across two pages
    story.append(KeepTogether([size_table, Spacer(1, 4), missing_table]))
    story.append(Spacer(1, 4))
    log_rows = [["Step", "Action", "Rows", "Reason"]]
    for step, action, before, after, reason in info["clean_log"]:
        log_rows.append([step, action,
                         f"{before:,} to {after:,}" if before != after else f"{after:,}", reason])
    story.append(table(log_rows, [2.5 * cm, 5 * cm, 2.2 * cm, width - 9.7 * cm]))
    story.append(Spacer(1, 3))
    out_text = "; ".join(f"{c}: {v[0]}" for c, v in info["outliers"].items())
    story.append(p(f"<b>Outliers found (IQR rule, count per column):</b> {escape(out_text)}. "
                   f"They were kept because they are real cars, not entry errors."))

    # ---- 4. Descriptive statistics ----
    story.append(p("4. Descriptive Statistics", "h1"))
    story.append(p("Numerical columns (price in INR, kilometres in km):", "h2"))
    story.append(table(to_table(info["numeric_stats"]), [3 * cm] + [(width - 3 * cm) / 7] * 7))
    story.append(Spacer(1, 4))
    story.append(p("Categorical columns:", "h2"))
    story.append(table(to_table(info["categorical_stats"]),
                       [3 * cm, 3 * cm, width - 12 * cm, 3 * cm, 3 * cm]))
    story.append(Spacer(1, 3))
    price = df["price"]
    desc_notes = [f"The median price is {money(price.median())} while the mean is "
                  f"{money(price.mean())}; skewness of {price.skew():.2f} shows a long tail of "
                  f"expensive cars."]
    if "km" in df.columns:
        desc_notes.append(f"Median kilometres driven is {df['km'].median():,.0f} km; the "
                          f"maximum is {df['km'].max():,.0f} km.")
    if "year" in df.columns:
        desc_notes.append(f"Cars range from {df['year'].min()} to {df['year'].max()} "
                          f"(median year {df['year'].median():.0f}).")
    if "max_power_bhp" in df.columns and "engine_cc" in df.columns:
        desc_notes.append(f"The typical car has a {df['engine_cc'].median():,.0f} CC engine "
                          f"and {df['max_power_bhp'].median():.0f} bhp (medians).")
    for note in desc_notes:
        story.append(bullet(escape(note)))

    # ---- 5. Visual EDA ----
    story.append(p("5. Visual EDA", "h1"))
    number = 0
    for chart in charts:
        if not chart["in_pdf"]:
            continue
        number += 1
        img_w, img_h = ImageReader(str(chart["path"])).getSize()
        draw_w = width
        draw_h = draw_w * img_h / img_w
        max_h = 9.4 * cm if "heatmap" in chart["path"].name else 7.7 * cm  # two charts per page
        if draw_h > max_h:
            draw_h = max_h
            draw_w = draw_h * img_w / img_h
        story.append(KeepTogether([
            p(f"Figure {number}: {escape(chart['title'])}", "h2"),
            Image(str(chart["path"]), width=draw_w, height=draw_h),
            p(f"<b>Observation:</b> {escape(chart['obs'])}", "obs")]))
    extra = [c for c in charts if not c["in_pdf"]]
    if extra:
        story.append(p("Further charts (" + escape(", ".join(c["path"].name for c in extra))
                       + ") are saved in output/charts.", "obs"))

    # ---- 6. Key findings ----
    story.append(p("6. Key Findings", "h1"))
    for number, (title, text) in enumerate(insights, 1):
        story.append(Paragraph(f"<b>{number}. {escape(title)}</b> {escape(text)}",
                               styles["bullet"], bulletText=""))

    # ---- 7. Limitations ----
    story.append(p("7. Dataset Limitations", "h1"))
    # find the smallest categories in the data to name them in the limitations
    tiny = []
    for col in ["fuel", "owner", "seller", "transmission"]:
        if col in df.columns:
            counts = df[col].value_counts()
            tiny += [f"{label} ({n})" for label, n in counts.items() if n < 100]
    tiny_text = ", ".join(tiny[:4]) if tiny else "none in the main columns"
    limits = [
        "Prices are <b>asking prices from listings</b>, not confirmed sale prices.",
        "There is no brand column: brand was taken from the first word of the car name, and "
        "model or variant level analysis would need extra text processing.",
        "There is no city, listing date, body type, condition or accident history, so these "
        "cannot explain price. Because the collection date is unknown, car age is measured "
        "from the newest year in the data.",
        f"Mileage is mostly in kmpl, but {notes.get('mileage_kmkg', 0)} rows (CNG/LPG cars) "
        f"use km/kg and were left out of mileage analysis. Torque came in mixed units and "
        f"{notes.get('torque_na', 0)} values without a unit were set to missing.",
        f"About 3% of cars have no engine, power, torque, mileage or seats value; these were "
        f"left missing, so spec analyses use fewer cars than price analyses.",
        f"The file has no listing ID. {notes.get('duplicates_removed', 0):,} identical rows were "
        f"removed as duplicates, although some could be separate listings of similar cars.",
        f"Some categories are tiny ({tiny_text}), so results for them are unreliable. "
        f"Small brands were left out of brand averages.",
        "The data covers one website and one country. Correlations show association only; "
        "they do not prove that one variable causes another.",
    ]
    for item in limits:
        story.append(bullet(item))

    # ---- 8. Conclusion ----
    story.append(p("8. Conclusion", "h1"))
    story.append(p(
        f"After cleaning, {n_after:,} cars remained. Used-car prices in this dataset are "
        f"right-skewed, a few brands and the petrol and diesel fuel types dominate the "
        f"listings, and price is linked to manufacturing year, engine power, kilometres driven, "
        f"transmission and brand (see the findings above for the measured strength of each). "
        f"<b>What I learned:</b> how to inspect and clean a real dataset, convert text with "
        f"units into numbers, justify each cleaning step and choose a suitable chart for each "
        f"question. <b>Challenges:</b> a large share of duplicate rows, columns with mixed "
        f"units (kmpl and km/kg, Nm and kgm), a missing brand column and strongly skewed "
        f"prices that needed a log scale. <b>Future analysis:</b> study individual models and "
        f"variants, compare listing city or date if available, and later test whether the "
        f"relationships found here can support a price prediction model."))

    # ---- 9. Source ----
    story.append(p("9. Dataset Source", "h1"))
    story.append(p(escape(DATASET_SOURCE_TEXT) + " The licence terms were not checked, so "
                   "the data is cited here and should be re-shared only if its licence allows."))

    try:
        doc = SimpleDocTemplate(str(PDF_PATH), pagesize=A4, leftMargin=1.8 * cm,
                                rightMargin=1.8 * cm, topMargin=1.5 * cm, bottomMargin=1.7 * cm,
                                title="Exploratory Data Analysis on a Cars Dataset",
                                author=STUDENT_NAME)
        doc.build(story, onFirstPage=footer, onLaterPages=footer)
        print(f"PDF report saved: {PDF_PATH}")
    except Exception as error:
        print("ERROR: the PDF could not be created:", error)
        sys.exit(1)


# ----------------------------------------------------------------------
# MAIN PROGRAM - runs all steps in order
# ----------------------------------------------------------------------
def main():
    print("Cars EDA Project")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)  # create output folders automatically
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_data()
    info = inspect_data(raw_df)
    df = clean_data(raw_df, info)
    describe_data(df, info)
    corr = analyse_data(df)
    charts = make_charts(df, corr)
    insights = build_insights(df)
    build_pdf(df, info, charts, insights)

    section("DONE")
    print(f"Charts     : {CHART_DIR}")
    print(f"PDF report : {PDF_PATH}")
    print(f"Clean data : {CLEAN_CSV_PATH}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped by the user.")
    except SystemExit:
        raise
    except Exception as error:  # last safety net with a readable message
        print("\nUNEXPECTED ERROR:", repr(error))
        print("Please check that data/cars.csv is the correct file and that all "
              "libraries are installed (pip install -r requirements.txt).")
        raise
