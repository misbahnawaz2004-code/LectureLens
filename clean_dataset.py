
import pandas as pd
import shutil
import os

input_file = "labelled_slides.csv"
backup_file = "labelled_slides_backup.csv"
output_file = "labelled_slides_cleaned.csv"

df = pd.read_csv(input_file)

df["Slide Text"] = df["Slide Text"].fillna("").astype(str)
df["Priority"] = df["Priority"].astype(str).str.strip()

corrections = {
    ("SPM Lecture 2.pdf", 3): "High Priority",
    ("SPM Lecture 2.pdf", 4): "High Priority",
    ("SPM Lecture 2.pdf", 7): "High Priority",
    ("SPM Lecture 2.pdf", 8): "High Priority",
    ("SPM Lecture 2.pdf", 9): "High Priority",
    ("SPM Lecture 2.pdf", 10): "Normal",
    ("SPM Lecture 2.pdf", 11): "High Priority",
    ("SPM Lecture 2.pdf", 12): "High Priority",
    ("SPM Lecture 2.pdf", 13): "High Priority",
    ("SPM Lecture 2.pdf", 14): "High Priority",
    ("SPM Lecture 2.pdf", 15): "High Priority",
    ("SPM Lecture 2.pdf", 16): "High Priority",
    ("SPM Lecture 2.pdf", 17): "High Priority",
    ("SPM Lecture 4.pdf", 4): "High Priority",
    ("SPM Lecture 4.pdf", 9): "High Priority",
    ("SPM Lecture 4.pdf", 14): "High Priority",
    ("SPM Lecture 4.pdf", 17): "High Priority",
    ("SPM Lecture 4.pdf", 18): "High Priority",
    ("SPM Lecture 4.pdf", 19): "High Priority",
    ("SPM Lecture 4.pdf", 20): "High Priority"
}

if not os.path.exists(backup_file):
    shutil.copy2(input_file, backup_file)

for (pdf, slide), priority in corrections.items():
    mask = (
        (df["PDF Name"] == pdf) &
        (df["Slide Number"] == slide)
    )
    df.loc[mask, "Priority"] = priority

text_variations = []

for (pdf, slide), group in df.groupby(["PDF Name", "Slide Number"]):
    unique_texts = group["Slide Text"].str.strip().unique()

    if len(unique_texts) > 1:
        text_variations.append({
            "PDF Name": pdf,
            "Slide Number": slide,
            "Different Text Versions": len(unique_texts)
        })

if text_variations:
    pd.DataFrame(text_variations).to_csv(
        "slides_with_text_variations.csv",
        index=False
    )

cleaned_df = df.drop_duplicates(
    subset=["PDF Name", "Slide Number"],
    keep="first"
)

cleaned_df = cleaned_df.reset_index(drop=True)

cleaned_df.to_csv(output_file, index=False)

print("\n===== DATASET CLEANING COMPLETE =====")
print("Original Rows:", len(df))
print("Cleaned Unique Slides:", len(cleaned_df))
print("Removed Duplicate Rows:", len(df) - len(cleaned_df))

print("\n===== FINAL PRIORITY COUNTS =====")
print(cleaned_df["Priority"].value_counts())

print("\nCleaned file saved:", output_file)
print("Original backup saved:", backup_file)

if text_variations:
    print("\nWARNING: Some slides have different text versions.")
    print("Check slides_with_text_variations.csv")
else:
    print("\nNo different text versions found for duplicate slides.")
