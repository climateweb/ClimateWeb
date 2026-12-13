import duckdb
import re

from constant import *

def get_data_from_csv(file_path):
  try:
    conn = duckdb.connect(database=':memory:', read_only=False)
    df = conn.execute(f"""
      SELECT *                   
        FROM read_csv_auto('{file_path}')
    ORDER BY conversation_id;
    """).fetchdf()

    print("Data loaded successfully!")
    print(f"Total rows loaded: {len(df)}")

    return df
  except Exception as e:
    print(f"Error loading data: {e}")
    return  


def preprocess(text):
    if not isinstance(text, str):
      return ""

    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text

def extract_entities(nlp, text):
  doc = nlp(text)
  entities = [(ent.text, ent.label_) for ent in doc.ents]
  return entities