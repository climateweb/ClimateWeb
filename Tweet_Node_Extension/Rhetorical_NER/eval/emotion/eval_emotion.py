import pandas as pd
import ast
import json
from sklearn.metrics import f1_score, classification_report, confusion_matrix

XLSX_PATH = "label_emotion_sentiment_master_file.xlsx"
OUTPUT_CSV = "emotion_result.csv"
TARGET_SHEET_1 = 'Emo_A (501-end)'
TARGET_SHEET_2 = 'Emo_B (501-end)'
CONFLICT_SHEET = 'emotion_conflict_C'
LABEL_ATT = 'emotions'
LABEL_1 = 'Label_B (1/0)'
NOTE_1 = 'Note_B (when 0)'
LABEL_2 = 'Label_A (1/0)'
NOTE_2 = 'Note_A (when 0)'
AGG_COLUMNS = {
    LABEL_1: 'max',
    LABEL_2: 'max',
    NOTE_1: 'first',
    NOTE_2: 'first'
}
EXTRA_COLUMN = 'dominant_emotion'

def parse_emotions_to_list(emotion_str):
    """Parse emotions JSON string and return list of keys sorted by values (descending)"""
    if pd.isna(emotion_str):
        return []
    
    try:
        data = ast.literal_eval(emotion_str)
        sorted_emotions = sorted(data.items(), key=lambda x: x[1], reverse=True)
        return [emotion for emotion, score in sorted_emotions]
    except:
        return []

def relaxed_topk_f1(y_true_list, y_pred_list, k=2):
    """Calculate relaxed top-k F1 score"""
    f1s = []

    for t, p in zip(y_true_list, y_pred_list):
        T = set(t[:k])
        P = set(p[:k])

        inter = len(T & P)

        if inter == 0:
            f1s.append(0.0)
            continue

        precision = inter / len(P) if len(P) > 0 else 0
        recall = inter / len(T) if len(T) > 0 else 0

        if precision + recall == 0:
            f1s.append(0.0)
        else:
            f1 = 2 * precision * recall / (precision + recall)
            f1s.append(f1)

    return sum(f1s) / len(f1s) if len(f1s) > 0 else 0.0

xls = pd.ExcelFile(XLSX_PATH)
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
    'conversation_id', 'text', EXTRA_COLUMN,
    LABEL_ATT, LABEL_1, NOTE_1,
    LABEL_2, NOTE_2
]

merged_df = pd.concat(dfs, ignore_index=True)
merged_df = merged_df[columns_to_keep]
score_columns = [LABEL_1, LABEL_2]

for col in score_columns:
    merged_df[col] = pd.to_numeric(merged_df[col], errors='coerce').fillna(0).astype(int)

merged_df['text'] = merged_df['text'].astype(str)
merged_df = merged_df.groupby(['conversation_id', 'text', LABEL_ATT, EXTRA_COLUMN], as_index=False).agg(AGG_COLUMNS)
merged_df['score_sum'] = merged_df[score_columns].sum(axis=1)

def determine_y_true(row):
    if row['score_sum'] >= 2:
        return row[EXTRA_COLUMN]  # Use dominant_emotion instead of emotions JSON
    elif pd.notna(row[NOTE_1]) and pd.notna(row[NOTE_2]) and row[NOTE_1] == row[NOTE_2]:
        return row[NOTE_1]
    else:
        return ''

def process_emotions(emotion_str):
    """Parse emotions JSON string and round to 2 decimal places"""
    if pd.isna(emotion_str):
        return emotion_str
    
    try:
        data = ast.literal_eval(emotion_str)
        rounded = {k: round(v, 2) for k, v in data.items()}
        return json.dumps(rounded, ensure_ascii=False)
    except:
        return emotion_str

merged_df['y_true'] = merged_df.apply(determine_y_true, axis=1)

# 讀取 CONFLICT_SHEET 的 y_true 並覆蓋
conflict_df = pd.read_excel(xls, sheet_name=CONFLICT_SHEET)
conflict_df['text'] = conflict_df['text'].astype(str)

print(f"\nLoaded {len(conflict_df)} rows from {CONFLICT_SHEET}")

override_count = 0
for idx, conflict_row in conflict_df.iterrows():
    conv_id = conflict_row['conversation_id']
    
    mask = (merged_df['conversation_id'] == conv_id) & \
           (merged_df['y_true'] == '')
    
    if mask.any():
        merged_df.loc[mask, 'y_true'] = conflict_row['y_true']
        override_count += mask.sum()

print(f"Overrode {override_count} rows with {CONFLICT_SHEET} y_true")

merged_df['y_true'] = merged_df['y_true'].replace('', 'none')

merged_df = merged_df.drop(['score_sum', LABEL_1, LABEL_2], axis=1)

eval_df = merged_df.copy()
eval_df['y_pred'] = eval_df[EXTRA_COLUMN]
eval_df['y_true'] = eval_df['y_true'].fillna('none').astype(str).str.lower()
eval_df['y_pred'] = eval_df['y_pred'].fillna('none').astype(str).str.lower()

macro_f1 = f1_score(eval_df['y_true'], eval_df['y_pred'], average='macro')
print(f"\nMacro F1 Score: {macro_f1:.4f}")

print("\n===== Classification Report =====")
print(classification_report(eval_df['y_true'], eval_df['y_pred'], digits=4))

print(f"\nTotal samples: {len(eval_df)}")

cm = confusion_matrix(eval_df['y_true'], eval_df['y_pred'])
labels = sorted(set(eval_df['y_true'].unique()) | set(eval_df['y_pred'].unique()))
cm_df = pd.DataFrame(cm, index=labels, columns=labels)
print(cm_df)

y_pred_list = []
y_true_list = []

for idx, row in eval_df.iterrows():
    y_pred_emotions = parse_emotions_to_list(row[LABEL_ATT])
    if not y_pred_emotions:
        y_pred_emotions = [row['y_pred']]
    y_pred_list.append(y_pred_emotions)
    
    y_true_main = str(row['y_true']).lower()
    y_true_list.append([y_true_main])

relaxed_f1 = relaxed_topk_f1(y_true_list, y_pred_list, k=2)
print(f"\nRelaxed Top-k F1 Score (k=2): {relaxed_f1:.4f}")

cm_output = "emotion_confusion_matrix.csv"
cm_df.to_csv(cm_output, encoding="utf-8")
print(f"\nConfusion matrix saved to: {cm_output}")

merged_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
print(f"Evaluation results saved to: {OUTPUT_CSV}")


