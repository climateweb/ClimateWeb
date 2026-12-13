import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

def generate_full_report(file_path):
    # 1. Load Data
    df = pd.read_csv(file_path)
    
    # 2. Define Logic to Get True Labels
    def get_true_label(row):
        # Normalize text
        def clean(text): return str(text).strip().lower() if pd.notna(text) else None
        
        # Logic: If Final_Decision is 1, Model was right. If 0, use Human Label.
        if row['Final_Decision'] == 1:
            return clean(row['sentiment'])
        else:
            return clean(row['Final_Decision_Human_Label'])

    df['true_sentiment'] = df.apply(get_true_label, axis=1)
    
    # Clean normalized prediction column as well
    df['pred_sentiment'] = df['sentiment'].apply(lambda x: str(x).strip().lower() if pd.notna(x) else None)
    
    # Remove any rows where we still don't have a label (e.g. human label was missing)
    df_clean = df.dropna(subset=['true_sentiment', 'pred_sentiment'])
    
    y_true = df_clean['true_sentiment']
    y_pred = df_clean['pred_sentiment']
    
    # 3. Print Text Report
    print("="*60)
    print("🏆 FINAL SENTIMENT ANALYSIS REPORT")
    print("="*60)
    print(classification_report(y_true, y_pred, digits=4))
    
    # 4. Generate Visualization
    labels = ['negative', 'neutral', 'positive']
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    
    plt.figure(figsize=(10, 5))
    
    # Confusion Matrix Heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels)
    plt.title('Confusion Matrix: Actual (Y) vs Predicted (X)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    plt.tight_layout()
    plt.show()

# Run it
generate_full_report("/path/to/climateweb/Tweet_Node_Extension/Sentiment_Topic_Modeling/topic_modeling_hpc/eval/senti_final_eval.csv")