import argparse
import pandas as pd
import spacy
import os
import json
import numpy as np

from utils import *
from constant import *

parser = argparse.ArgumentParser()
parser.add_argument("--chunk_id", type=int, required=True)
args = parser.parse_args()

CHUNK_ID = args.chunk_id
CHUNK_SIZE = 10240
OUTPUT_DIR = "ner_chunks"
os.makedirs(OUTPUT_DIR, exist_ok=True)

df = get_data_from_csv(TWEET_FILE_PATH)
df = df[df["language"] == "en"].copy()
df["clean_text"] = df["text"].apply(preprocess)

start = CHUNK_ID * CHUNK_SIZE
end = min(start + CHUNK_SIZE, len(df))

df_chunk = df.iloc[start:end]
texts = df_chunk["clean_text"].tolist()

print(f"[Chunk {CHUNK_ID}] rows {start} to {end} ({len(texts)} texts)")


# ================================
# GPU setup
# ================================
if spacy.prefer_gpu():
    spacy.require_gpu()
    gpu_ok = True
else:
    gpu_ok = False

print(f"Using GPU = {gpu_ok}")


nlp = spacy.load("en_core_web_trf")
for pipe in ["tagger", "parser", "attribute_ruler", "lemmatizer", "textcat"]:
    if pipe in nlp.pipe_names:
        nlp.disable_pipe(pipe)

print("Active pipeline:", nlp.pipe_names)

nlp.max_length = 20000000


# ================================
# Verify transformer is on GPU
# ================================
try:
    device = nlp.get_pipe("transformer").model.model.device
    print(f"Transformer device = {device}")
except:
    print("WARNING: cannot inspect transformer device")


def run_ner(texts, conv_ids):
    batch_size = 128 
    docs = nlp.pipe(texts, batch_size=batch_size)

    out_conv = []
    out_text = []
    out_ents = []

    for doc, cid in zip(docs, conv_ids):
        ents = [{"text": ent.text, "label": ent.label_} for ent in doc.ents]
        out_conv.append(cid)
        out_text.append(doc.text)
        out_ents.append(json.dumps(ents))

    return pd.DataFrame({
        "conversation_id": out_conv,
        "text_for_NER": out_text,
        "named_entities": out_ents
    })



conv_ids = df_chunk["conversation_id"].to_numpy().tolist()
df_out = run_ner(texts, conv_ids)

outfile = f"{OUTPUT_DIR}/ner_chunk_{CHUNK_ID:03d}.csv"
df_out.to_csv(outfile, index=False)

print(f"[Chunk {CHUNK_ID}] saved {outfile}")
