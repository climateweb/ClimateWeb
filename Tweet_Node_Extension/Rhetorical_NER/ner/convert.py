# import torch
import pandas as pd
import ast

from utils import * 

TWEET_FILE_PATH="tweet.csv"
OUTPUT_FILE_PATH="output_ner_eval.csv"

# df_result = pd.DataFrame({
#     "reply_id": df["reply_id"],
#     "reply_text": df["reply_text"],
# })

# # print("rows:", len(df), "unique reply_id:", df_result['reply_id'].nunique())
# # dups = df[df.duplicated(subset=['reply_id'], keep=False)].sort_values('reply_id')
# # print(dups[['reply_id']].head(50))

# df_de_duplicate = df_result.drop_duplicates(subset=['reply_id'], keep='first')
# df_de_duplicate.to_csv(OUTPUT_FILE_PATH, index=False)


def expand_named_entities(df):
    rows = []

    for _, row in df.iterrows():
        conv_id = row["conversation_id"]
        text_for_ner = row["text_for_NER"]

        try:
            entities = ast.literal_eval(row["named_entities"])
        except Exception:
            entities = []

        if len(entities) == 0:
            rows.append({
                "conversation_id": conv_id,
                "text_for_NER": text_for_ner,
                "text": "",
                "label": ""
            })
            continue

        for ent in entities:
            rows.append({
                "conversation_id": conv_id,
                "text_for_NER": text_for_ner,
                "text": ent.get("text", ""),
                "label": ent.get("label", "")
            })

    return pd.DataFrame(rows)


df = get_data_from_csv(TWEET_FILE_PATH)
df = df[df['language'] == 'en']
print(f"Total samples: {len(df)}")
# df_sample = df.sample(n=800) 
# df_out = expand_named_entities(df_sample)
# df_out.to_csv(OUTPUT_FILE_PATH, index=False)
# print(f"Done! Expanded file saved to {OUTPUT_FILE_PATH}")