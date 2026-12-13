import pandas as pd

XLSX_PATH = "label_emotion_sentiment_master_file.xlsx"
CONFLICT_SHEET = "emotion_conflict_Erin"

df = pd.read_excel(XLSX_PATH, sheet_name=CONFLICT_SHEET)

total = len(df)

target_types = ["Two dominant", "Fall to second"]

counts = df["Type"].value_counts()

result = {
    t: {
        "count": counts.get(t, 0),
        "ratio": counts.get(t, 0) / total
    }
    for t in target_types
}

result_df = pd.DataFrame(result).T
result_df["ratio_percent"] = result_df["ratio"] * 100

print(f"\n===== Type Distribution (All Categories) =====")
print(counts)
print(f"\nTotal samples: {total}")

print(f"\n===== Target Types Statistics =====")
print(result_df)
print(f"\nTarget types total: {result_df['count'].sum()} ({result_df['ratio_percent'].sum():.2f}%)")
