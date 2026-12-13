import pandas as pd
import ast
import json
from sklearn.metrics import f1_score, classification_report, confusion_matrix

CSV_PATH = "emotion_conflict_Erin.csv"

df = pd.read_csv(CSV_PATH)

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

def prepare_labels(row):
    """Prepare y_pred and y_true based on Type"""
    if pd.notna(row['Type']) and row['Type'] == 'Two dominant':
        y_pred_list = parse_emotions_to_list(row['emotions'])
        y_true_main = str(row['y_true']).lower() if pd.notna(row['y_true']) else 'none'
        y_true_second = str(row['second_emotion']).lower() if pd.notna(row['second_emotion']) else ''
        y_true_list = [y_true_main, y_true_second] if y_true_second else [y_true_main]
    else:
        y_pred_list = [str(row['dominant_emotion']).lower()] if pd.notna(row['dominant_emotion']) else ['none']
        y_true_list = [str(row['y_true']).lower()] if pd.notna(row['y_true']) else ['none']
    
    return y_pred_list, y_true_list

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

y_pred_list = []
y_true_list = []

for idx, row in df.iterrows():
    y_pred, y_true = prepare_labels(row)
    y_pred_list.append(y_pred)
    y_true_list.append(y_true)

relaxed_f1 = relaxed_topk_f1(y_true_list, y_pred_list, k=2)

print(f"\nTotal samples: {len(df)}")
print(f"\nRelaxed Top-k F1 Score (k=2): {relaxed_f1:.4f}")

y_true_flat = df['y_true'].fillna('none').astype(str).str.lower()
y_pred_flat = df['dominant_emotion'].fillna('none').astype(str).str.lower()

macro_f1 = f1_score(y_true_flat, y_pred_flat, average='macro', zero_division=0)
weighted_f1 = f1_score(y_true_flat, y_pred_flat, average='weighted', zero_division=0)

print(f"\nTraditional Macro F1 Score: {macro_f1:.4f}")
print(f"Traditional Weighted F1 Score: {weighted_f1:.4f}")

print("\n===== Classification Report (Traditional) =====")
print(classification_report(y_true_flat, y_pred_flat, digits=4, zero_division=0))
