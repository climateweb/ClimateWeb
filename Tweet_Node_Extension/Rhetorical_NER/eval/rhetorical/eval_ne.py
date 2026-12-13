import pandas as pd
from sklearn.metrics import f1_score, classification_report

xlsx_path = "output_rhetorical_eval.xlsx"
output_csv = "rhetorical_labelled_merge_conflict_ne.csv"
sheet_prefix = "data_"

xls = pd.ExcelFile(xlsx_path)

# target_sheets = [s for s in xls.sheet_names if s.startswith(sheet_prefix)]
target_sheets = [
    "data_Nash",
    "data_Erin",
]

print("Found sheets:", target_sheets)

dfs = []
for sheet in target_sheets:
    df = pd.read_excel(xls, sheet_name=sheet)
    df["__source_sheet"] = sheet 
    dfs.append(df)

merged_df = pd.concat(dfs, ignore_index=True)

columns_to_keep = [
    'conversation_id', 'text', 'rhetorical_style', 
    'Nash (1/0)', 'Nash note', 
    'Erin (1/0)', 'Erin note', 
]
merged_df = merged_df[columns_to_keep]

score_columns = ['Nash (1/0)', 'Erin (1/0)']
for col in score_columns:
    merged_df[col] = pd.to_numeric(merged_df[col], errors='coerce').fillna(0).astype(int)

merged_df['text'] = merged_df['text'].astype(str)

merged_df = merged_df.groupby(['conversation_id', 'text', 'rhetorical_style'], as_index=False).agg({
    'Nash (1/0)': 'max',
    'Erin (1/0)': 'max',
    'Nash note': 'first',
    'Erin note': 'first'
})


merged_df['score_sum'] = merged_df[score_columns].sum(axis=1)

# 新增 y_true 欄位
def determine_y_true(row):
    if row['score_sum'] >= 2:
        return row['rhetorical_style']
    elif pd.notna(row['Nash note']) and pd.notna(row['Erin note']) and row['Nash note'] == row['Erin note']:
        return row['Nash note']
    else:
        return ''

merged_df['y_true'] = merged_df.apply(determine_y_true, axis=1)
merged_df = merged_df[merged_df['y_true'] == '']
merged_df = merged_df.rename(columns={'Nash note': 'Annotator 1', 'Erin note': 'Annotator 2'})
merged_df = merged_df.drop(['score_sum', 'Nash (1/0)', 'Erin (1/0)'], axis=1)

# merged_df['y_true'] = merged_df.apply(lambda row: row['rhetorical_style'] if (row['score_sum'] >= 2 or row['score_sum'] == 0) else 'OTHER', axis=1)
# merged_df = merged_df[merged_df['y_true'] == 'OTHER']
# merged_df = merged_df.drop('score_sum', axis=1)

# eval_df = merged_df.rename(columns={'label': 'y_pred'})

# input_csv = "ner_labelled_resolved.csv"
# eval_df = pd.read_csv(input_csv)
# macro_f1 = f1_score(eval_df['y_true'], eval_df['y_pred'], average='macro')
# print(f"\nMacro F1 Score (excluding OTHER): {macro_f1:.4f}")

# print("\n===== Classification Report (excluding OTHER) =====")
# print(classification_report(eval_df['y_true'], eval_df['y_pred'], digits=4))

# print(f"\nTotal samples: {len(eval_df)}")
# print(f"Samples used for evaluation (excluding OTHER): {len(eval_df)}")

merged_df.to_csv(output_csv, index=False, encoding="utf-8")

# print(f"\nSaved merged CSV to: {output_csv}")


