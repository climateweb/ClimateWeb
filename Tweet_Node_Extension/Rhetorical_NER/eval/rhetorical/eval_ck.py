import pandas as pd
import ast
import json
from sklearn.metrics import f1_score, classification_report, confusion_matrix

# RHETORICAL
XLSX_PATH = "output_rhetorical_eval.xlsx"
OUTPUT_CSV = "rhetorical_result.csv"
TARGET_SHEET_1 = 'data_Nash'
TARGET_SHEET_2 = 'data_Erin'
CONFLICT_SHEET = 'conflict_squad2'
LABEL_ATT = 'rhetorical_style'
LABEL_1 = 'Nash (1/0)'
NOTE_1 = 'Nash note'
LABEL_2 = 'Erin (1/0)'
NOTE_2 = 'Erin note'
AGG_COLUMNS = {
    LABEL_1: 'max',
    LABEL_2: 'max',
    NOTE_1: 'first',
    NOTE_2: 'first'
}

xls = pd.ExcelFile(XLSX_PATH)

# target_sheets = [s for s in xls.sheet_names if s.startswith(sheet_prefix)]
target_sheets = [
    TARGET_SHEET_1,
    TARGET_SHEET_2,
]
print("Found sheets:", target_sheets)

dfs = []
for sheet in target_sheets:
    df = pd.read_excel(xls, sheet_name=sheet)
    df["__source_sheet"] = sheet 
    dfs.append(df)

columns_to_keep = [
    'conversation_id', 'text',
    LABEL_ATT, LABEL_1, NOTE_1,
    LABEL_2, NOTE_2
]

merged_df = pd.concat(dfs, ignore_index=True)
merged_df = merged_df[columns_to_keep]
score_columns = [LABEL_1, LABEL_2]

for col in score_columns:
    merged_df[col] = pd.to_numeric(merged_df[col], errors='coerce').fillna(0).astype(int)

merged_df['text'] = merged_df['text'].astype(str)
merged_df = merged_df.groupby(['conversation_id', 'text', LABEL_ATT], as_index=False).agg(AGG_COLUMNS)
merged_df['score_sum'] = merged_df[score_columns].sum(axis=1)

# 讀取 CONFLICT_SHEET 的 y_true 並覆蓋
conflict_df = pd.read_excel(xls, sheet_name=CONFLICT_SHEET)
conflict_df['text'] = conflict_df['text'].astype(str)
print(f"\nLoaded {len(conflict_df)} rows from {CONFLICT_SHEET}")

# 新增 y_true 欄位
def determine_y_true(row):
    if row['score_sum'] >= 2:
        return row[LABEL_ATT]
    elif pd.notna(row[NOTE_1]) and pd.notna(row[NOTE_2]) and row[NOTE_1] == row[NOTE_2]:
        return row[NOTE_1]
    else:
        return ''

merged_df['y_true'] = merged_df.apply(determine_y_true, axis=1)



# 只用 conversation_id 進行覆蓋
# 只在原本 y_true 為空的情況下進行覆蓋
override_count = 0
for idx, conflict_row in conflict_df.iterrows():
    conv_id = conflict_row['conversation_id']
    
    mask = (merged_df['conversation_id'] == conv_id) & \
           (merged_df['y_true'] == '')  # 只在 y_true 為空時覆蓋
    
    if mask.any():
        merged_df.loc[mask, 'y_true'] = conflict_row['y_true']
        override_count += mask.sum()

print(f"Overrode {override_count} rows with {CONFLICT_SHEET} y_true")

# 診斷：檢查 y_true 為空的記錄數量
empty_y_true_1 = len(merged_df[merged_df['y_true'] == ''])
non_empty_y_true_1 = len(merged_df[merged_df['y_true'] != ''])
print(f"First batch - Before filter: {len(merged_df)} rows")
print(f"  - y_true != '': {non_empty_y_true_1}")
print(f"  - y_true == '': {empty_y_true_1}")

# 保存第一個處理結果
merged_df_1 = merged_df[merged_df['y_true'] != ''].copy()
merged_df_1 = merged_df_1.drop(['score_sum', LABEL_1, LABEL_2], axis=1)

print(f"First batch results (after filter): {len(merged_df_1)} rows")

######################################
# 第二個處理區塊：獨立處理
TARGET_SHEET_1 = 'data_A'
TARGET_SHEET_2 = 'data_B'
CONFLICT_SHEET = 'conflict_C'
LABEL_ATT = 'rhetorical_style'
LABEL_1 = 'A (1/0)'
NOTE_1 = 'A note'
LABEL_2 = 'B (1/0)'
NOTE_2 = 'B note'
AGG_COLUMNS = {
    LABEL_1: 'max',
    LABEL_2: 'max',
    NOTE_1: 'first',
    NOTE_2: 'first'
}
target_sheets = [
    TARGET_SHEET_1,
    TARGET_SHEET_2,
]
print("\nFound sheets:", target_sheets)

dfs = []
for sheet in target_sheets:
    df = pd.read_excel(xls, sheet_name=sheet)
    df["__source_sheet"] = sheet 
    dfs.append(df)

columns_to_keep = [
    'conversation_id', 'text',
    LABEL_ATT, LABEL_1, NOTE_1,
    LABEL_2, NOTE_2
]

merged_df = pd.concat(dfs, ignore_index=True)
merged_df = merged_df[columns_to_keep]
score_columns = [LABEL_1, LABEL_2]

for col in score_columns:
    merged_df[col] = pd.to_numeric(merged_df[col], errors='coerce').fillna(0).astype(int)

merged_df['text'] = merged_df['text'].astype(str)
merged_df = merged_df.groupby(['conversation_id', 'text', LABEL_ATT], as_index=False).agg(AGG_COLUMNS)
merged_df['score_sum'] = merged_df[score_columns].sum(axis=1)

# 新增 y_true 欄位
def determine_y_true(row):
    if row['score_sum'] >= 2:
        return row[LABEL_ATT]
    elif pd.notna(row[NOTE_1]) and pd.notna(row[NOTE_2]) and row[NOTE_1] == row[NOTE_2]:
        return row[NOTE_1]
    else:
        return ''

merged_df['y_true'] = merged_df.apply(determine_y_true, axis=1)

# 讀取 CONFLICT_SHEET 的 y_true 並覆蓋
conflict_df = pd.read_excel(xls, sheet_name=CONFLICT_SHEET)
conflict_df['text'] = conflict_df['text'].astype(str)

print(f"\nLoaded {len(conflict_df)} rows from {CONFLICT_SHEET}")

# 只用 conversation_id 進行覆蓋
# 只在原本 y_true 為空的情況下進行覆蓋
override_count = 0
for idx, conflict_row in conflict_df.iterrows():
    conv_id = conflict_row['conversation_id']
    
    mask = (merged_df['conversation_id'] == conv_id) & \
           (merged_df['y_true'] == '')  # 只在 y_true 為空時覆蓋
    
    if mask.any():
        merged_df.loc[mask, 'y_true'] = conflict_row['y_true']
        override_count += mask.sum()

print(f"Overrode {override_count} rows with {CONFLICT_SHEET} y_true")

# 診斷：檢查 y_true 為空的記錄數量
empty_y_true_2 = len(merged_df[merged_df['y_true'] == ''])
non_empty_y_true_2 = len(merged_df[merged_df['y_true'] != ''])
print(f"Second batch - Before filter: {len(merged_df)} rows")
print(f"  - y_true != '': {non_empty_y_true_2}")
print(f"  - y_true == '': {empty_y_true_2}")

# 保存第二個處理結果
merged_df_2 = merged_df[merged_df['y_true'] != ''].copy()
merged_df_2 = merged_df_2.drop(['score_sum', LABEL_1, LABEL_2], axis=1)

print(f"Second batch results (after filter): {len(merged_df_2)} rows")

######################################
# 合併兩個結果
merged_df = pd.concat([merged_df_1, merged_df_2], ignore_index=True)

eval_df = merged_df.rename(columns={LABEL_ATT: 'y_pred'})
eval_df['y_true'] = eval_df['y_true'].fillna('').astype(str)
eval_df['y_pred'] = eval_df['y_pred'].fillna('').astype(str)

macro_f1 = f1_score(eval_df['y_true'], eval_df['y_pred'], average='macro')
print(f"\nMacro F1 Score: {macro_f1:.4f}")

print("\n===== Classification Report =====")
print(classification_report(eval_df['y_true'], eval_df['y_pred'], digits=4))

print(f"\nTotal samples: {len(eval_df)}")

# Confusion Matrix
print("\n===== Confusion Matrix =====")
cm = confusion_matrix(eval_df['y_true'], eval_df['y_pred'])
labels = sorted(eval_df['y_true'].unique())
cm_df = pd.DataFrame(cm, index=labels, columns=labels)
print(cm_df)

# Save confusion matrix to CSV
cm_output = "rhetorical_confusion_matrix.csv"
cm_df.to_csv(cm_output, encoding="utf-8")
print(f"\nConfusion matrix saved to: {cm_output}")

merged_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
print(f"\nSaved merged CSV to: {OUTPUT_CSV}")


