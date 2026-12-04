"""Extract reference phonemes and audit the existing project datasets.

Run from the repository root:
    python src/preprocess_data.py --validate-only
    python src/preprocess_data.py --input INPUT_CSV --output OUTPUT_CSV

Validation does not regenerate datasets. The audit includes preliminary feature
files until they are replaced by split-aware feature engineering.
"""

import argparse
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


# ========== SETTINGS ==========

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FEATURES_DIR = ROOT / "data" / "features"
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "data_audit.csv"

VOWELS = set("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())
CONSONANTS = set("B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y Z ZH".split())
PHONEMES = VOWELS | CONSONANTS
SCALARS = [
    "num_words", "avg_word_length", "num_phonemes", "phonemes_per_word",
    "num_syllables", "syllables_per_word", "vowel_ratio", "consonant_ratio",
    "num_consonant_clusters", "clusters_per_word", "max_cluster_length",
    "num_g2p_words",
]

VALID_PHONEMES = PHONEMES


# ========== PHONEME EXTRACTION ==========

WORD_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)?")

# Loaded on first use, since both take a few seconds
_cmu = None
_g2p = None


@lru_cache(maxsize=None)
def pronounce_word(word):
    global _cmu, _g2p

    if _cmu is None:
        import cmudict

        _cmu = cmudict.dict()

    if word in _cmu:
        phones = _cmu[word][0]
        source = "cmudict"

    else:
        if _g2p is None:
            from g2p_en import G2p

            _g2p = G2p()

        predicted = _g2p(word)

        phones = [
            phone for phone in predicted
            if isinstance(phone, str)
            and re.sub(r"\d", "", phone) in VALID_PHONEMES
        ]

        source = "g2p" if phones else "unresolved"

    # Drop stress markers: "AH0" -> "AH"
    phones = [re.sub(r"\d", "", phone) for phone in phones]

    return phones, source


def extract_phonemes(text):
    words = WORD_PATTERN.findall(str(text).lower())

    phonemes = []
    word_phonemes = []
    g2p_words = []
    unresolved_words = []

    for word in words:
        phones, source = pronounce_word(word)

        phonemes.extend(phones)
        word_phonemes.append(" ".join(phones))

        if source == "g2p":
            g2p_words.append(word)
        elif source == "unresolved":
            unresolved_words.append(word)

    return {
        "phonemes": " ".join(phonemes),
        # Same phonemes with word boundaries kept, e.g. "DH AH | K AE T"
        "word_phonemes": " | ".join(word_phonemes),
        "num_phonemes": len(phonemes),
        "g2p_words": ", ".join(g2p_words),
        "unresolved_words": ", ".join(unresolved_words),
    }


def add_phonemes(df):
    """Return a copy of df with phoneme columns built from reference_text."""
    phoneme_columns = pd.DataFrame(
        [extract_phonemes(text) for text in df["reference_text"]],
        index=df.index,
    )

    df = df.drop(columns=phoneme_columns.columns, errors="ignore")
    return pd.concat([df, phoneme_columns], axis=1)


def print_summary(df):
    print("\n--- PHONEME COMPLETION ---")
    print("Total clips:", len(df))
    print("Clips using G2P:", (df["g2p_words"] != "").sum())
    print("Clips with unresolved words:", (df["unresolved_words"] != "").sum())

    vocabulary = {
        word.strip()
        for entry in df["g2p_words"] if entry
        for word in entry.split(",")
    }
    print("Unique words pronounced with G2P:", len(vocabulary))


# ========== DATA AUDIT ==========

def validate_data():
    checks = []

    # Save each check so the audit can be reproduced and referenced later.
    def record(name, status, details):
        checks.append({"check": name, "status": status, "details": details})
        print(f"{status:7} | {name}: {details}")

    def check(name, condition, details):
        record(name, "PASS" if condition else "FAIL", details)

    def warn(name, count, details):
        record(name, "WARNING" if count else "PASS", details)

    def save():
        RESULTS.mkdir(parents=True, exist_ok=True)
        report = pd.DataFrame(checks)
        report.to_csv(OUTPUT, index=False)
        print("\nAudit summary:")
        print(report["status"].value_counts().to_string())
        print(f"\nReport saved to {OUTPUT}")
        return int((report["status"] == "FAIL").any())

    # Empty transcript/phoneme metadata strings are preserved intentionally.
    paths = {
        "raw": RAW_DIR / "train-other-500_base.en_results.csv",
        "processed": PROCESSED_DIR / "train-other-500_base.en_processed.csv.gz",
        "features": FEATURES_DIR / "train-other-500_base.en_features.csv.gz",
        "dev": FEATURES_DIR / "dev-other_base.en_features.csv",
        "dev_processed": PROCESSED_DIR / "dev-other_base.en_processed.csv",
    }
    required = {
        "raw": {"audio_id", "speaker_id", "reference_text", "predicted_text",
                "wer", "reference_words", "word_errors"},
        "processed": {"audio_id", "speaker_id", "wer", "reference_text",
                      "predicted_text", "phonemes", "word_phonemes",
                      "num_phonemes", "g2p_words", "unresolved_words"},
        "features": {"audio_id", "speaker_id", "wer", *SCALARS,
                     *(f"ph_{p}" for p in PHONEMES)},
        "dev": {"audio_id", "speaker_id", "wer"},
        "dev_processed": {"audio_id", "speaker_id", "wer", "reference_text",
                          "predicted_text", "phonemes", "word_phonemes",
                          "num_phonemes", "g2p_words", "unresolved_words"},
    }
    datasets = {}
    print("DATA VALIDATION AUDIT\n")
    for name, path in paths.items():
        if not path.is_file():
            record(f"{name} file", "FAIL", f"Missing {path}")
            continue
        try:
            df = pd.read_csv(path, keep_default_na=False,
                             dtype={"audio_id": str, "speaker_id": str})
        except (OSError, ValueError) as exc:
            record(f"{name} file", "FAIL", str(exc))
            continue
        missing = required[name] - set(df.columns)
        check(f"{name} schema", not missing,
              f"{len(df):,} rows, {len(df.columns)} columns; missing: {sorted(missing)}")
        if missing:
            continue
        ids = df["audio_id"]
        blank = int(ids.str.strip().eq("").sum() + df["speaker_id"].str.strip().eq("").sum())
        duplicates = int(ids.duplicated().sum())
        check(f"{name} IDs", blank == 0 and duplicates == 0 and len(df) > 0,
              f"{blank} blank IDs, {duplicates} duplicate audio IDs, "
              f"{df['speaker_id'].nunique():,} speakers")
        if not blank and not duplicates and len(df):
            datasets[name] = df

    if len(datasets) != len(paths):
        return save()

    raw = datasets["raw"].set_index("audio_id")
    processed = datasets["processed"].set_index("audio_id")
    features = datasets["features"].set_index("audio_id")
    dev = datasets["dev"]

    # Align rows using audio IDs, not the original row order.
    for name, df in [("processed", processed), ("features", features)]:
        missing = len(raw.index.difference(df.index))
        extra = len(df.index.difference(raw.index))
        check(f"raw vs {name} IDs", missing == 0 and extra == 0,
              f"{missing} missing, {extra} extra")
        common = raw.index.intersection(df.index)
        for column in ["speaker_id", "wer"]:
            a, b = raw.loc[common, column], df.loc[common, column]
            if column == "wer":
                same = np.isclose(pd.to_numeric(a, errors="coerce"),
                                  pd.to_numeric(b, errors="coerce"), rtol=0, atol=1e-10)
            else:
                same = a.eq(b)
            mismatches = int((~same).sum())
            check(f"raw vs {name} {column}", mismatches == 0, f"{mismatches} mismatches")
        if name == "processed":
            for column in ["reference_text", "predicted_text"]:
                mismatches = int(raw.loc[common, column].ne(df.loc[common, column]).sum())
                check(f"raw vs processed {column}", mismatches == 0, f"{mismatches} mismatches")

    # Verify that the development feature table matches its processed source.
    dev_source = datasets["dev_processed"].set_index("audio_id")
    dev_features = dev.set_index("audio_id")
    missing = len(dev_source.index.difference(dev_features.index))
    extra = len(dev_features.index.difference(dev_source.index))
    check("Dev processed vs features IDs", missing == 0 and extra == 0,
          f"{missing} missing, {extra} extra")
    common = dev_source.index.intersection(dev_features.index)
    mismatches = int(dev_source.loc[common, "speaker_id"].ne(
        dev_features.loc[common, "speaker_id"]).sum())
    check("Dev processed vs features speaker_id", mismatches == 0,
          f"{mismatches} mismatches")
    same = np.isclose(pd.to_numeric(dev_source.loc[common, "wer"], errors="coerce"),
                      pd.to_numeric(dev_features.loc[common, "wer"], errors="coerce"),
                      rtol=0, atol=1e-10)
    mismatches = int((~same).sum())
    check("Dev processed vs features WER", mismatches == 0,
          f"{mismatches} mismatches")

    # WER can exceed 1 when the recognition system inserts extra words.
    wer = pd.to_numeric(raw["wer"], errors="coerce")
    check("WER validity", np.isfinite(wer).all() and wer.ge(0).all(),
          f"{int((~np.isfinite(wer) | wer.lt(0)).sum())} invalid values")
    words = pd.to_numeric(raw["reference_words"], errors="coerce")
    errors = pd.to_numeric(raw["word_errors"], errors="coerce")
    valid = (np.isfinite(words) & np.isfinite(errors) & words.gt(0) & errors.ge(0)
             & words.mod(1).eq(0) & errors.mod(1).eq(0))
    check("WER count validity", valid.all(), f"{int((~valid).sum())} invalid count rows")
    mismatches = int((~np.isclose(wer[valid], errors[valid] / words[valid],
                                  rtol=0, atol=1e-10)).sum())
    check("WER count consistency", mismatches == 0, f"{mismatches} mismatches among valid counts")
    record("WER distribution", "INFO", f"mean={wer.mean():.6f}; median={wer.median():.6f}; "
           f"zero={wer.eq(0).sum():,}; p99={wer.quantile(.99):.6f}; max={wer.max():.6f}")
    extreme = int(wer.gt(1).sum())
    warn("WER above 100%", extreme, f"{extreme} clips; retained for later investigation")
    empty_ref = int(raw["reference_text"].str.strip().eq("").sum())
    check("Reference text", empty_ref == 0, f"{empty_ref} empty references")
    record("Empty ASR predictions", "INFO", f"{raw['predicted_text'].str.strip().eq('').sum()} clips")

    # Check the processed phonemes and pronunciation metadata.
    phone_lists = processed["phonemes"].str.split()
    phone_counts = phone_lists.str.len()
    invalid = set(p for phones in phone_lists for p in phones) - PHONEMES
    check("Phoneme vocabulary", not invalid, f"Unexpected symbols: {sorted(invalid)}")
    check("Processed phoneme counts", phone_counts.eq(pd.to_numeric(processed['num_phonemes'], errors='coerce')).all(),
          "Compare stored counts with actual phoneme sequences")
    flat = processed["word_phonemes"].str.replace("|", " ", regex=False).str.split().str.join(" ")
    mismatch = int(flat.ne(phone_lists.str.join(" ")).sum())
    check("Phoneme word boundaries", mismatch == 0, f"{mismatch} inconsistent sequences")
    unresolved = int(processed["unresolved_words"].str.strip().ne("").sum())
    warn("Unresolved pronunciations", unresolved, f"{unresolved} clips")
    record("G2P coverage", "INFO", f"{processed['g2p_words'].str.strip().ne('').sum():,} clips using G2P")

    # Only the expected feature columns may enter the modeling dataset.
    ph = [f"ph_{p}" for p in sorted(PHONEMES)]
    bi = [c for c in features if c.startswith("bi_")]
    unexpected = set(features.columns) - {"speaker_id", "wer", *SCALARS, *ph, *bi}
    valid_bi = all(len(c.split("_")) == 3 and set(c.split("_")[1:]) <= PHONEMES for c in bi)
    check("Feature schema", len(bi) == 20 and valid_bi and not unexpected,
          f"{len(SCALARS)} scalar, {len(ph)} phoneme, {len(bi)} bigram features; unexpected: {sorted(unexpected)}")
    x = features[SCALARS + ph + bi].apply(pd.to_numeric, errors="coerce")
    invalid_values = int((~np.isfinite(x.to_numpy())).sum())
    check("Numeric features", invalid_values == 0, f"{invalid_values} missing or nonfinite values")
    check("Nonnegative features", x.ge(0).all().all(), f"{int(x.lt(0).sum().sum())} negative values")
    ratios = ["vowel_ratio", "consonant_ratio", *ph, *bi]
    check("Frequency ranges", x[ratios].ge(0).all().all() and x[ratios].le(1).all().all(), "Expected range: 0 to 1")
    expected = x["num_phonemes"].gt(0).astype(int)
    bad = int((~np.isclose(x[ph].sum(axis=1), expected, atol=1e-9)).sum())
    check("Phoneme frequency sums", bad == 0, f"{bad} inconsistent rows")
    bad = int((~np.isclose(x["vowel_ratio"] + x["consonant_ratio"], expected, atol=1e-9)).sum())
    check("Vowel/consonant ratio sums", bad == 0, f"{bad} inconsistent rows")
    check("Selected bigram frequency sums", x[bi].sum(axis=1).le(1 + 1e-9).all(),
          "Selected bigrams must sum to at most 1")
    common = processed.index.intersection(features.index)
    bad = int((~np.isclose(x.loc[common, 'num_phonemes'], phone_counts.loc[common], atol=1e-9)).sum())
    check("Feature phoneme counts", bad == 0, f"{bad} mismatches with processed data")
    empty = int(x["num_words"].eq(0).sum())
    warn("Empty phonetic word sequences", empty, f"{empty} clips")

    # Reproduce the existing speaker-grouped 80/20 split (seed 42).
    groups = features["speaker_id"]
    split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train, test = next(split.split(features, groups=groups))
    train_speakers = set(groups.iloc[train])
    test_speakers = set(groups.iloc[test])
    overlap = train_speakers & test_speakers
    check("Train/test speaker separation", not overlap,
          f"Train: {len(train):,} clips / {len(train_speakers)} speakers; "
          f"test: {len(test):,} clips / {len(test_speakers)} speakers; overlap: {len(overlap)}")
    overlap = set(groups) & set(dev["speaker_id"])
    check("Dev/modeling speaker separation", not overlap, f"{len(overlap)} overlapping speakers")
    record("Bigram selection protocol", "WARNING", "Existing top bigrams were selected before the split; revise in modeling phase")
    return save()

# ========== PREPROCESSING ENTRY POINT ==========

def preprocess_data(input_file, output_file):
    # Never replace an existing dataset, including the input itself.
    if output_file.exists():
        raise FileExistsError(f"Output file already exists: {output_file}")

    df = pd.read_csv(input_file, keep_default_na=False,
                     dtype={"audio_id": str, "speaker_id": str})

    required = {"audio_id", "speaker_id", "reference_text", "predicted_text", "wer"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Input dataset is empty.")
    if df["audio_id"].str.strip().eq("").any() or df["audio_id"].duplicated().any():
        raise ValueError("Blank or duplicate audio IDs.")
    if df["speaker_id"].str.strip().eq("").any():
        raise ValueError("Blank speaker IDs.")
    if df["reference_text"].str.strip().eq("").any():
        raise ValueError("Empty reference text.")
    wer = pd.to_numeric(df["wer"], errors="coerce")
    if not np.isfinite(wer).all() or wer.lt(0).any():
        raise ValueError("Invalid WER values.")

    # Retain original metadata and WER. Derive phones from references only.
    processed = add_phonemes(df)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(output_file, index=False, mode="x")
    print_summary(processed)
    print(f"\nResults saved to {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Preprocess or validate speech data.")
    parser.add_argument("--validate-only", action="store_true",
                        help="Audit existing datasets without regenerating them.")
    parser.add_argument("--input", type=Path, help="Raw transcription CSV.")
    parser.add_argument("--output", type=Path, help="New processed CSV or CSV.GZ.")
    args = parser.parse_args()

    if args.validate_only:
        if args.input is not None or args.output is not None:
            parser.error("--validate-only cannot be combined with --input or --output.")
        return validate_data()

    if args.input is None or args.output is None:
        parser.error("Provide --input and --output, or use --validate-only.")

    preprocess_data(args.input, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
