import pandas as pd
import glob

files = sorted(glob.glob("ner_chunks/ner_chunk_*.csv"))
dfs = [pd.read_csv(f) for f in files]
out = pd.concat(dfs, ignore_index=True)
out.to_csv("output_ner_full.csv", index=False)
print("Saved output_ner_full.csv")