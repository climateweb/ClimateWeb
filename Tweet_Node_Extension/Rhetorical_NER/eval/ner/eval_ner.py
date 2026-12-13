import pandas as pd
import ast
import json
from sklearn.metrics import f1_score, classification_report, confusion_matrix

# NER
INPUT_CSV = "ner_labelled.csv"
XLSX_PATH = "output_ner_eval.xlsx"
OUTPUT_CSV = "ner_result.csv"
TARGET_SHEET_1 = 'conflict_squad2'
TARGET_SHEET_2 = 'conflict_Nash'
LABEL_ATT = 'y_true'
xls = pd.ExcelFile(XLSX_PATH)

# target_sheets = [s for s in xls.sheet_names if s.startswith(sheet_prefix)]
target_sheets = [
    TARGET_SHEET_1,
    TARGET_SHEET_2,
]
print("Found sheets:", target_sheets)

csv_df = pd.read_csv(INPUT_CSV)
csv_df['text'] = csv_df['text'].astype(str)

excel_dfs = []
for sheet in target_sheets:
    df = pd.read_excel(xls, sheet_name=sheet)
    df["__source_sheet"] = sheet
    df['text'] = df['text'].astype(str)
    excel_dfs.append(df)

excel_merged = pd.concat(excel_dfs, ignore_index=True)

# CSV 需要保留 label 欄位作為 y_pred
csv_columns = ['conversation_id', 'text', 'label', LABEL_ATT]
excel_columns = ['conversation_id', 'text', 'label', LABEL_ATT]

csv_df_keep = csv_df[csv_columns].copy()
excel_merged_keep = excel_merged[excel_columns].copy()
merged_df = csv_df_keep.copy()

for idx, excel_row in excel_merged_keep.iterrows():
    conv_id = excel_row['conversation_id']
    text = excel_row['text']
    label = excel_row['label']
    
    mask = (merged_df['conversation_id'] == conv_id) & \
           (merged_df['text'] == text) & \
           (merged_df['label'] == label)
    
    if mask.any():
        merged_df.loc[mask, LABEL_ATT] = excel_row[LABEL_ATT]

# 確保 y_true 都是字串類型，並處理 NaN 值
merged_df[LABEL_ATT] = merged_df[LABEL_ATT].fillna('').astype(str)

eval_df = merged_df.rename(columns={'label': 'y_pred'})
eval_df['y_pred'] = eval_df['y_pred'].fillna('').astype(str)

# input_csv = "ner_labelled_resolved.csv"
# eval_df = pd.read_csv(input_csv)
macro_f1 = f1_score(eval_df['y_true'], eval_df['y_pred'], average='macro')
print(f"\nMacro F1 Score (excluding OTHER): {macro_f1:.4f}")

print("\n===== Classification Report (excluding OTHER) =====")
print(classification_report(eval_df['y_true'], eval_df['y_pred'], digits=4))

print(f"\nTotal samples: {len(eval_df)}")
print(f"Samples used for evaluation (excluding OTHER): {len(eval_df)}")

# Confusion Matrix
print("\n===== Confusion Matrix =====")
cm = confusion_matrix(eval_df['y_true'], eval_df['y_pred'])
labels = sorted(eval_df['y_true'].unique())
cm_df = pd.DataFrame(cm, index=labels, columns=labels)
print(cm_df)

# Save confusion matrix to CSV
cm_output = "ner_confusion_matrix.csv"
cm_df.to_csv(cm_output, encoding="utf-8")
print(f"\nSaved confusion matrix to: {cm_output}")

merged_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

print(f"Saved merged CSV to: {OUTPUT_CSV}")


