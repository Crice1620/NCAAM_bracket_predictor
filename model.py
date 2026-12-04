# ============================================================
# MARCH MADNESS PREDICTOR (AUTO-BID + AT-LARGE + SEEDING)
# Predicts NCAA Tournament selection (auto/at-large) + seeds
# Run this entire cell with Shift + Enter
# ============================================================

# 1. INSTALL DEPENDENCIES
import sys
import subprocess
import warnings
from pathlib import Path
from datetime import datetime, timedelta
from io import StringIO
import re
import time
import zipfile
import io

packages = [
    "pandas>=2.1",
    "numpy>=1.26",
    "requests>=2.31",
    "lxml>=5.0",
    "html5lib>=1.1",
    "beautifulsoup4>=4.12",
    "rapidfuzz>=3.0",
    "scikit-learn>=1.4",
    "joblib>=1.3",
]

print("Installing/checking required packages...")
subprocess.check_call([
    sys.executable, "-m", "pip", "install", *packages
])

# 2. IMPORT LIBRARIES
import joblib
import numpy as np
import pandas as pd
import requests

from rapidfuzz import process, fuzz

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    mean_absolute_error
)

warnings.filterwarnings("ignore", category=FutureWarning)


# 3. PROJECT SETTINGS
ROOT = Path.cwd() / "march_madness_predictor"
CACHE = ROOT / "cache"
OUT = Path.home() / "Documents" / "march_madness_predictor" / "outputs"

CACHE.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

TRAIN_SEASONS = [
    2015, 2016, 2017, 2018, 2019,
    2021, 2022, 2023, 2024, 2025
]

TARGET_SEASON = 2026

SELECTION_SUNDAY = {
    2015: "2015-03-15",
    2016: "2016-03-13",
    2017: "2017-03-12",
    2018: "2018-03-11",
    2019: "2019-03-17",
    2021: "2021-03-14",
    2022: "2022-03-13",
    2023: "2023-03-12",
    2024: "2024-03-17",
    2025: "2025-03-16",
    2026: "2026-03-15"
}

BASE_FEATURES = [
    "rank",
    "barthag",
    "adj_o",
    "adj_d",
    "adj_o_rank",
    "adj_d_rank",
    "wab",
    "wab_rank",
    "current_rank"
]

CONF_FEATURES = [
    "conf_barthag_diff",
    "conf_rank_diff",
    "conf_wab_diff",
    "is_conf_top_barthag",
    "is_conf_top_wab"
]

MODEL_FEATURES = BASE_FEATURES + CONF_FEATURES

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; MarchMadnessResearchProject/1.0)"
}

FORCE_REFRESH = False


# 4. HELPER FUNCTIONS
def normalize_team_name(value):
    value = str(value).lower().strip()
    value = value.replace("&", " and ")
    value = re.sub(r"[.'’]", "", value)
    value = re.sub(r"[^a-z0-9\s]", " ", value)

    tokens = value.split()
    if not tokens:
        return ""

    aliases = {
        "ole miss": "mississippi",
        "uconn": "connecticut",
        "little rock": "arkansas little rock",
        "cal state bakersfield": "california state bakersfield",
        "csu bakersfield": "california state bakersfield",
    }

    name = " ".join(tokens)
    if name in aliases:
        name = aliases[name]
        tokens = name.split()

    if tokens[0] == "st":
        tokens[0] = "saint"
    elif tokens[-1] == "st":
        tokens[-1] = "state"

    if tokens[0] == "nc":
        tokens = ["north", "carolina"] + tokens[1:]
    elif tokens[0] == "n" and len(tokens) > 1 and tokens[1] == "c":
        tokens = ["north", "carolina"] + tokens[2:]

    return "".join(tokens)


def get_snapshot_date(year):
    selection_day = datetime.strptime(SELECTION_SUNDAY[year], "%Y-%m-%d")
    return (selection_day + timedelta(days=1)).strftime("%Y%m%d")


# 5. DOWNLOAD & STANDARDIZE BART TORVIK DATA
def get_torvik_snapshot(year):
    snapshot_cache = CACHE / f"torvik_{year}.csv"
    archive_cache = CACHE / f"torvik_archive_{year}.csv"
    target_date = get_snapshot_date(year)

    if snapshot_cache.exists() and not FORCE_REFRESH:
        print(f"  Using cached Torvik snapshot for {year}")
        return pd.read_csv(snapshot_cache)

    if archive_cache.exists() and not FORCE_REFRESH:
        print(f"  Loading cached Torvik archive for {year}")
        archive = pd.read_csv(archive_cache, dtype={"date": str})
    else:
        url = (
            "https://barttorvik.com/timemachine/bundles/"
            f"{year}_team_results_daily.zip"
        )
        print(f"  Downloading {year} Torvik archive...", flush=True)
        response = requests.get(url, headers=HEADERS, timeout=180)
        response.raise_for_status()

        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
            csv_files = [
                name for name in z.namelist()
                if name.lower().endswith(".csv")
            ]
            if not csv_files:
                raise ValueError(f"No CSV found in {year} Torvik archive.")

            with z.open(csv_files[0]) as file:
                archive = pd.read_csv(file, dtype={"date": str})

        archive.to_csv(archive_cache, index=False)

    archive["date"] = (
        archive["date"]
        .astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.strip()
    )

    snapshot = archive[archive["date"] == target_date].copy()
    if snapshot.empty:
        available_dates = sorted(archive["date"].dropna().unique())
        raise ValueError(
            f"No Torvik data found for {target_date} ({year}). "
            f"Available dates near target: "
            f"{[d for d in available_dates if d.startswith(str(year))][-15:]}"
        )

    snapshot.drop(columns=["date"], inplace=True)
    snapshot.to_csv(snapshot_cache, index=False)
    print(f"  Retrieved {len(snapshot)} teams for {target_date}", flush=True)
    return snapshot


def standardize_torvik(raw, year):
    raw = raw.copy()
    raw.columns = [
        re.sub(r"[^a-z0-9]+", "_", str(c).lower()).strip("_")
        for c in raw.columns
    ]

    def find_column(candidates):
        return next((c for c in candidates if c in raw.columns), None)

    team_col = find_column(["team", "team_name", "school"])
    if team_col is None:
        raise ValueError(
            f"Could not identify team column for {year}. "
            f"Available columns: {list(raw.columns)}"
        )

    conf_col = find_column(["conf", "conference", "league"])

    metric_aliases = {
        "rank": ["rank", "rk"],
        "barthag": ["barthag"],
        "adj_o": ["adjoe", "adj_o"],
        "adj_d": ["adjde", "adj_d"],
        "adj_o_rank": ["oe_rk", "adj_o_rk"],
        "adj_d_rank": ["de_rk", "adj_d_rk"],
        "wab": ["wab"],
        "wab_rank": ["wab_rk"],
        "current_rank": ["cur_rk", "rank"]
    }

    data = pd.DataFrame({
        "team": raw[team_col].astype(str).str.strip(),
        "conf": (
            raw[conf_col].astype(str).str.strip()
            if conf_col else "UNK"
        ),
        "season": year
    })

    for target, candidates in metric_aliases.items():
        source = find_column(candidates)
        data[target] = (
            pd.to_numeric(raw[source], errors="coerce")
            if source else np.nan
        )

    data["team_key"] = data["team"].map(normalize_team_name)
    data = data[data["team_key"].ne("")]
    data = data.drop_duplicates("team_key").reset_index(drop=True)

    if len(data) < 300:
        raise ValueError(
            f"Only {len(data)} teams returned for {year}. "
            "Expected a full Division I snapshot."
        )

    return data


def add_conference_features(df):
    df = df.copy()
    if "conf" not in df.columns:
        df["conf"] = "UNK"
    df["conf"] = df["conf"].fillna("UNK").astype(str).str.strip()

    conf_means = df.groupby(["season", "conf"])[["barthag", "rank", "wab"]].transform("mean")
    df["conf_barthag_diff"] = df["barthag"] - conf_means["barthag"]
    df["conf_rank_diff"] = conf_means["rank"] - df["rank"]
    df["conf_wab_diff"] = df["wab"] - conf_means["wab"]

    top_barthag = df.groupby(["season", "conf"])["barthag"].transform("max")
    top_wab = df.groupby(["season", "conf"])["wab"].transform("max")

    df["is_conf_top_barthag"] = (df["barthag"] == top_barthag).astype(int)
    df["is_conf_top_wab"] = (df["wab"] == top_wab).astype(int)

    for col in CONF_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    return df


# 6. SCRAPE NCAA TOURNAMENT SEEDS & AUTO-BID SIGNALS
def scrape_seeds(year):
    cache_file = CACHE / f"seeds_{year}.csv"

    if cache_file.exists() and not FORCE_REFRESH:
        cached = pd.read_csv(cache_file)
        if not cached.empty:
            return cached

    url = (
        "https://en.wikipedia.org/wiki/"
        f"{year}_NCAA_Division_I_men%27s_basketball_tournament"
    )
    print(f"  Scraping tournament seeds for {year}...")
    response = requests.get(url, headers=HEADERS, timeout=40)
    response.raise_for_status()

    tables = pd.read_html(StringIO(response.text))
    parsed = []

    for table in tables:
        table = table.copy()
        if isinstance(table.columns, pd.MultiIndex):
            table.columns = [
                "_".join(
                    str(part)
                    for part in col
                    if str(part).lower() != "nan"
                ).strip("_")
                for col in table.columns
            ]

        normalized = {
            re.sub(r"[^a-z0-9]+", "_", str(col).lower()).strip("_"): col
            for col in table.columns
        }

        seed_col = next(
            (original for key, original in normalized.items() if "seed" in key),
            None
        )
        team_col = next(
            (
                normalized[key]
                for key in normalized
                if key in {"school", "team", "team_name", "school_team"}
            ),
            None
        )
        qual_col = next(
            (
                original
                for key, original in normalized.items()
                if any(k in key for k in ["qual", "berth", "bid", "type"])
            ),
            None
        )

        if seed_col is None or team_col is None:
            continue

        cols = [seed_col, team_col] + ([qual_col] if qual_col else [])
        subset = table[cols].copy()
        if qual_col:
            subset.columns = ["seed", "team", "qual_raw"]
        else:
            subset.columns = ["seed", "team"]
            subset["qual_raw"] = np.nan

        subset["seed"] = pd.to_numeric(
            subset["seed"].astype(str).str.extract(r"(\d{1,2})")[0],
            errors="coerce"
        )
        subset["team"] = subset["team"].astype(str).str.strip()

        subset = subset[
            subset["seed"].between(1, 16)
            & subset["team"].str.lower().ne("nan")
            & subset["team"].str.lower().ne("school")
            & subset["team"].str.len().gt(1)
        ]

        if not subset.empty:
            parsed.append(subset)

    if not parsed:
        raise ValueError(f"Could not scrape tournament seeds for {year}.")

    seeds = pd.concat(parsed, ignore_index=True)
    seeds["team_key"] = seeds["team"].map(normalize_team_name)
    seeds = seeds.drop_duplicates("team_key")
    seeds["season"] = year

    # Parse explicit automatic qualifier if Wikipedia table provides one
    qual_str = seeds["qual_raw"].fillna("").astype(str).str.lower()
    seeds["explicit_auto_bid"] = np.where(
        qual_str.str.contains(r"\bauto\b|\baq\b", regex=True),
        1,
        np.where(qual_str.str.contains(r"at.large|\bal\b", regex=True), 0, np.nan)
    )

    if len(seeds) < 64:
        raise ValueError(f"Only {len(seeds)} tournament teams found for {year}.")

    if len(seeds) != 68:
        print(
            f"  WARNING: Found {len(seeds)} teams instead of 68. "
            "The Wikipedia page may omit First Four teams."
        )

    seeds.to_csv(cache_file, index=False)
    time.sleep(0.5)
    return seeds


def infer_auto_bid_labels(merged_df):
    df = merged_df.copy()
    df["auto_bid"] = 0

    if "explicit_auto_bid" not in df.columns:
        df["explicit_auto_bid"] = np.nan

    tourney_mask = df["made_tournament"] == 1
    if not tourney_mask.any():
        df["at_large_bid"] = 0
        return df

    explicit_mask = tourney_mask & df["explicit_auto_bid"].notna()
    df.loc[explicit_mask, "auto_bid"] = df.loc[explicit_mask, "explicit_auto_bid"].astype(int)

    missing_explicit_seasons = df.loc[
        tourney_mask & df["explicit_auto_bid"].isna(), "season"
    ].unique()

    for yr in missing_explicit_seasons:
        yr_tourney = df[(df["season"] == yr) & (df["made_tournament"] == 1)].copy()
        for conf_name, grp in yr_tourney.groupby("conf"):
            if conf_name == "UNK" or grp.empty:
                continue
            ranked = grp.sort_values(
                by=["seed", "wab", "barthag"],
                ascending=[False, True, True]
            )
            df.loc[ranked.index[0], "auto_bid"] = 1

    df["at_large_bid"] = ((df["made_tournament"] == 1) & (df["auto_bid"] == 0)).astype(int)
    return df


# 7. MATCH TORVIK TEAMS TO TOURNAMENT TEAMS
def match_team_key(key, candidate_keys, threshold=90):
    if key in candidate_keys:
        return key, "exact_normalized", 100
    match = process.extractOne(key, candidate_keys, scorer=fuzz.ratio)
    if match and match[1] >= threshold:
        return match[0], "fuzzy_rapidfuzz", int(round(match[1]))
    return None, "unmatched", 0


def collect_season(year):
    ratings = standardize_torvik(get_torvik_snapshot(year), year)
    labels = scrape_seeds(year)

    ratings["team_key"] = ratings["team"].map(normalize_team_name)
    labels["team_key"] = labels["team"].map(normalize_team_name)

    torvik_keys = set(ratings["team_key"])
    matched_keys = []
    match_types = []
    match_scores = []

    for k in labels["team_key"]:
        mk, mtype, mscore = match_team_key(k, torvik_keys)
        matched_keys.append(mk)
        match_types.append(mtype)
        match_scores.append(mscore)

    audit = labels.copy()
    audit["matched_team_key"] = matched_keys
    audit["match_type"] = match_types
    audit["match_score"] = match_scores

    torvik_lookup = ratings.set_index("team_key")["team"].to_dict()
    audit["torvik_team"] = audit["matched_team_key"].map(torvik_lookup)

    audit.to_csv(OUT / f"name_match_audit_{year}.csv", index=False)

    unmatched = audit[audit["matched_team_key"].isna()]
    if not unmatched.empty:
        print(
            f"\n  WARNING: {len(unmatched)} tournament teams "
            f"could not be matched in {year}:"
        )
        print(unmatched["team"].to_list())

    matched_count = audit["matched_team_key"].nunique()
    print(
        f"  {year}: {len(ratings)} Torvik teams; "
        f"{matched_count} unique tournament teams matched."
    )

    if matched_count < 64:
        raise ValueError(
            f"Only {matched_count} tournament teams matched "
            f"in {year}. Review the name matching audit."
        )

    seed_lookup = (
        audit.dropna(subset=["matched_team_key"])
        .drop_duplicates("matched_team_key")
        .set_index("matched_team_key")[["seed", "explicit_auto_bid"]]
    )

    data = ratings.merge(
        seed_lookup,
        left_on="team_key",
        right_index=True,
        how="left"
    )
    data["made_tournament"] = data["seed"].notna().astype(int)
    data = add_conference_features(data)
    data = infer_auto_bid_labels(data)

    data.to_csv(CACHE / f"season_{year}.csv", index=False)
    return data


# 8. MODEL PIPELINE & SELECTION/SEEDING HELPERS
def make_model(estimator):
    return Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median", keep_empty_features=True)
        ),
        ("model", estimator)
    ])


def select_68_with_auto_and_at_large(current_df, auto_probs, at_large_probs):
    """
    1. Assigns 1 automatic bid per conference to the highest auto-bid probability team
       (up to 32 conferences / available conferences).
    2. Fills remaining spots up to 68 from non-auto-bid teams with highest at-large probability.
    """
    df = current_df.copy()
    df["auto_bid_prob"] = auto_probs
    df["at_large_prob"] = at_large_probs
    df["selection_type"] = "none"
    df["selection_probability"] = 0.0

    # Step 1: Automatic qualifiers (top auto_bid_prob per conference)
    valid_confs = df[df["conf"].notna() & (df["conf"] != "UNK")].copy()
    auto_indices = []

    for conf_name, grp in valid_confs.groupby("conf"):
        best_idx = grp["auto_bid_prob"].idxmax()
        auto_indices.append(best_idx)

    # Cap auto bids at 32 in case extra conference labels exist
    if len(auto_indices) > 32:
        auto_indices = (
            df.loc[auto_indices]
            .sort_values("auto_bid_prob", ascending=False)
            .head(32)
            .index.tolist()
        )

    df.loc[auto_indices, "selection_type"] = "automatic"
    df.loc[auto_indices, "selection_probability"] = df.loc[auto_indices, "auto_bid_prob"]

    # Step 2: At-large bids for remaining slots up to 68
    remaining_slots = max(0, 68 - len(auto_indices))
    remaining_pool = df[df["selection_type"] == "none"].sort_values(
        "at_large_prob", ascending=False
    )
    at_large_indices = remaining_pool.head(remaining_slots).index.tolist()

    df.loc[at_large_indices, "selection_type"] = "at_large"
    df.loc[at_large_indices, "selection_probability"] = df.loc[at_large_indices, "at_large_prob"]

    selected = df[df["selection_type"] != "none"].copy()
    return selected


def assign_68_seeds(selected_df, seed_scores):
    """Assigns predicted seeds 1..16 across the 68 selected teams."""
    field = selected_df.copy()
    field["seed_score"] = seed_scores
    field = field.sort_values("seed_score", ascending=True).reset_index(drop=True)

    seed_counts = [4] * 10 + [6] + [4] * 4 + [6]
    if len(field) == 68:
        field["predicted_seed"] = np.repeat(np.arange(1, 17), seed_counts)
    else:
        field["predicted_seed"] = np.clip(
            np.rint(field["seed_score"]), 1, 16
        ).astype(int)

    return field.sort_values(
        ["predicted_seed", "selection_probability"],
        ascending=[True, False]
    ).reset_index(drop=True)


# 9. CHRONOLOGICAL VALIDATION
def validate(data):
    rows = []
    validation_years = [year for year in TRAIN_SEASONS if year >= 2018]

    for year in validation_years:
        train = data[data["season"] < year].copy()
        test = data[data["season"] == year].copy()

        if train.empty or test.empty or train["made_tournament"].nunique() < 2:
            continue

        # 1) Automatic qualifier model
        auto_model = make_model(
            RandomForestClassifier(
                n_estimators=500,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            )
        )
        auto_model.fit(train[MODEL_FEATURES], train["auto_bid"])
        test_auto_probs = auto_model.predict_proba(test[MODEL_FEATURES])[:, 1]

        # 2) At-large selection model (trained on non-auto-bid teams)
        at_large_train = train[train["auto_bid"] == 0]
        at_large_model = make_model(
            RandomForestClassifier(
                n_estimators=500,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            )
        )
        at_large_model.fit(at_large_train[MODEL_FEATURES], at_large_train["at_large_bid"])
        test_at_large_probs = at_large_model.predict_proba(test[MODEL_FEATURES])[:, 1]

        # Combined selection prediction for historical evaluation
        combined_probs = np.maximum(test_auto_probs, test_at_large_probs)
        actual_field_size = int(test["made_tournament"].sum())
        pred_selected = np.zeros(len(test), dtype=int)
        pred_selected[np.argsort(combined_probs)[-actual_field_size:]] = 1

        # Evaluate automatic bid top-per-conference hit rate
        actual_auto_teams = set(test.loc[test["auto_bid"] == 1, "team_key"])
        pred_auto_teams = set()
        for _, grp in test[test["conf"] != "UNK"].groupby("conf"):
            pred_auto_teams.add(test.loc[grp["auto_bid_prob"].idxmax() if "auto_bid_prob" in grp else grp.index[np.argmax(test_auto_probs[test.index.get_indexer(grp.index)])], "team_key"])
        auto_hit_rate = (
            len(actual_auto_teams & pred_auto_teams) / len(actual_auto_teams)
            if actual_auto_teams else np.nan
        )

        # 3) Seed model on historical tournament teams
        training_tourney = train[train["made_tournament"] == 1].dropna(subset=["seed"])
        actual_tourney = test[test["made_tournament"] == 1].dropna(subset=["seed"])
        seed_mae = np.nan

        if len(actual_tourney) and len(training_tourney):
            seed_model = make_model(
                RandomForestRegressor(
                    n_estimators=500,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1
                )
            )
            seed_model.fit(training_tourney[MODEL_FEATURES], training_tourney["seed"])
            seed_preds = np.clip(
                np.rint(seed_model.predict(actual_tourney[MODEL_FEATURES])),
                1,
                16
            )
            seed_mae = mean_absolute_error(actual_tourney["seed"], seed_preds)

        try:
            auc = roc_auc_score(test["made_tournament"], combined_probs)
        except ValueError:
            auc = np.nan

        try:
            at_large_auc = roc_auc_score(test["at_large_bid"], test_at_large_probs)
        except ValueError:
            at_large_auc = np.nan

        rows.append({
            "test_season": year,
            "scraped_field_size": actual_field_size,
            "selection_accuracy": accuracy_score(test["made_tournament"], pred_selected),
            "precision": precision_score(test["made_tournament"], pred_selected, zero_division=0),
            "recall": recall_score(test["made_tournament"], pred_selected, zero_division=0),
            "f1": f1_score(test["made_tournament"], pred_selected, zero_division=0),
            "roc_auc": auc,
            "at_large_roc_auc": at_large_auc,
            "auto_bid_hit_rate": auto_hit_rate,
            "seed_mae": seed_mae
        })

        print(
            f"  Validation {year}: "
            f"Acc={rows[-1]['selection_accuracy']:.3f}, "
            f"F1={rows[-1]['f1']:.3f}, "
            f"AtLarge AUC={at_large_auc:.3f}, "
            f"Auto Hit={auto_hit_rate:.3f}, "
            f"Seed MAE={seed_mae:.2f}"
        )

    result = pd.DataFrame(rows)
    result.to_csv(OUT / "chronological_validation.csv", index=False)
    return result


# 10. TRAIN FINAL MODELS + PREDICT 2026
def predict_target_season(data):
    training = data[data["season"].isin(TRAIN_SEASONS)].copy()
    current = data[data["season"] == TARGET_SEASON].copy()

    if current.empty:
        raise ValueError(f"No {TARGET_SEASON} Torvik data found.")
    if training.empty or training["made_tournament"].nunique() < 2:
        raise ValueError("Not enough historical data to train the models.")

    # 1) Automatic qualifier model
    print(f"\nTraining automatic qualifier model on {len(training)} team-season rows...")
    auto_model = make_model(
        RandomForestClassifier(
            n_estimators=700,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    )
    auto_model.fit(training[MODEL_FEATURES], training["auto_bid"])
    current_auto_probs = auto_model.predict_proba(current[MODEL_FEATURES])[:, 1]

    # 2) At-large selection model
    at_large_training = training[training["auto_bid"] == 0]
    print(f"Training at-large selection model on {len(at_large_training)} non-auto-bid rows...")
    at_large_model = make_model(
        RandomForestClassifier(
            n_estimators=700,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    )
    at_large_model.fit(at_large_training[MODEL_FEATURES], at_large_training["at_large_bid"])
    current_at_large_probs = at_large_model.predict_proba(current[MODEL_FEATURES])[:, 1]

    # Combine into 68-team field
    selected_68 = select_68_with_auto_and_at_large(
        current,
        current_auto_probs,
        current_at_large_probs
    )
    if len(selected_68) != 68:
        raise ValueError(f"Expected 68 selected teams but found {len(selected_68)}.")

    # 3) Seed model on historical tournament teams
    training_seeds = training[training["made_tournament"] == 1].dropna(subset=["seed"])
    print(f"Training seed model on {len(training_seeds)} historical tournament teams...")
    seed_model = make_model(
        RandomForestRegressor(
            n_estimators=700,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
    )
    seed_model.fit(training_seeds[MODEL_FEATURES], training_seeds["seed"])
    seed_scores = seed_model.predict(selected_68[MODEL_FEATURES])

    field = assign_68_seeds(selected_68, seed_scores)

    output_cols = [
        "team",
        "conf",
        "selection_type",
        "selection_probability",
        "auto_bid_prob",
        "at_large_prob",
        "predicted_seed",
        "seed_score"
    ] + BASE_FEATURES

    field[output_cols].to_csv(
        OUT / f"predicted_{TARGET_SEASON}_field.csv",
        index=False
    )

    joblib.dump(auto_model, OUT / "auto_bid_model.joblib")
    joblib.dump(at_large_model, OUT / "at_large_model.joblib")
    joblib.dump(seed_model, OUT / "seeding_model.joblib")

    importance = pd.DataFrame({
        "feature": MODEL_FEATURES,
        "auto_bid_importance": auto_model.named_steps["model"].feature_importances_,
        "at_large_importance": at_large_model.named_steps["model"].feature_importances_,
        "seeding_importance": seed_model.named_steps["model"].feature_importances_,
    })
    importance.sort_values("at_large_importance", ascending=False).to_csv(
        OUT / "feature_importance.csv",
        index=False
    )

    print(f"\n{TARGET_SEASON} PREDICTED 68-TEAM TOURNAMENT FIELD")
    print("-" * 75)
    print(
        field[["team", "conf", "selection_type", "selection_probability", "predicted_seed"]]
        .to_string(
            index=False,
            formatters={"selection_probability": "{:.1%}".format}
        )
    )
    return field


# 11. RUN THE COMPLETE PROJECT
print("=" * 65)
print("MARCH MADNESS AUTO-BID + AT-LARGE + SEEDING PREDICTOR")
print(f"Project folder: {ROOT}")
print("=" * 65)

all_seasons = []
seasons = TRAIN_SEASONS + [TARGET_SEASON]

for index, year in enumerate(seasons, start=1):
    print(f"\n[{index}/{len(seasons)}] Processing {year}...")
    season_cache = CACHE / f"season_{year}.csv"

    if season_cache.exists() and not FORCE_REFRESH:
        print(f"  Loading cached season data for {year}...")
        season_data = pd.read_csv(season_cache)
        if "conf" not in season_data.columns:
            snap = standardize_torvik(get_torvik_snapshot(year), year)
            conf_map = snap.set_index("team_key")["conf"].to_dict()
            season_data["conf"] = season_data["team_key"].map(conf_map).fillna("UNK")
        if (
            "explicit_auto_bid" not in season_data.columns
            or "auto_bid" not in season_data.columns
            or "at_large_bid" not in season_data.columns
        ):
            season_data = add_conference_features(season_data)
            season_data = infer_auto_bid_labels(season_data)
    else:
        season_data = collect_season(year)

    all_seasons.append(season_data)

data = pd.concat(all_seasons, ignore_index=True)

for feature in BASE_FEATURES + CONF_FEATURES:
    if feature not in data.columns:
        data[feature] = np.nan

data.to_csv(OUT / "all_team_seasons.csv", index=False)

print("\n" + "=" * 65)
print("CHRONOLOGICAL VALIDATION")
print("=" * 65)
validation_results = validate(data)

if not validation_results.empty:
    print("\nAVERAGE VALIDATION METRICS")
    print(
        validation_results
        .select_dtypes(include="number")
        .mean()
        .round(3)
        .to_string()
    )

print("\n" + "=" * 65)
print(f"GENERATING {TARGET_SEASON} PREDICTIONS")
print("=" * 65)
predicted_field = predict_target_season(data)

print("\n" + "=" * 65)
print("PROJECT COMPLETE")
print("=" * 65)
print(f"\nPredicted field: {OUT / f'predicted_{TARGET_SEASON}_field.csv'}")
print(f"Validation:      {OUT / 'chronological_validation.csv'}")
print(f"Feature import.: {OUT / 'feature_importance.csv'}")
print(f"All data:        {OUT / 'all_team_seasons.csv'}")
print(f"\nAll output files are saved in: {OUT}")
