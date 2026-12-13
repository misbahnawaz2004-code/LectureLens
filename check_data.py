
import pandas as pd

df = pd.read_csv("labelled_slides.csv")

df["Slide Text"] = df["Slide Text"].fillna("").astype(str)
df["Priority"] = df["Priority"].astype(str).str.strip()

print("\n===== DATASET SUMMARY =====")
print("Total Rows:", len(df))
print("Unique Slides:", df.drop_duplicates(["PDF Name", "Slide Number"]).shape[0])

print("\n===== PRIORITY COUNTS =====")
print(df["Priority"].value_counts())

grouped = df.groupby(["PDF Name", "Slide Number"])

conflicts = []

for (pdf, slide), group in grouped:
    labels = group["Priority"].unique()

    if len(labels) > 1:
        conflicts.append({
            "PDF Name": pdf,
            "Slide Number": slide,
            "Labels": ", ".join(labels),
            "Slide Text": group["Slide Text"].iloc[0]
        })

conflict_df = pd.DataFrame(conflicts)

conflict_df.to_csv("conflicting_slides.csv", index=False)

print("\n===== CONFLICTING SLIDES =====")
print("Total Conflicting Slides:", len(conflict_df))
print(conflict_df[["PDF Name", "Slide Number", "Labels"]].to_string(index=False))

print("\nConflicting slides saved in conflicting_slides.csv")
