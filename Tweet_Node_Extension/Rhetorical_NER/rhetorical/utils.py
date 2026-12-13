import duckdb
import numpy as np
import re
# from transformers import AutoModelForCausalLM, AutoTokenizer
# from sklearn.metrics import f1_score, accuracy_score

from constant import *

def map_labels(label_name):
  return R_LABEL_MAPPING.get(label_name, -1)

# def compute_metrics(eval_pred):
#   predictions, labels = eval_pred
#   predictions = np.argmax(predictions, axis=1)
  
#   f1_macro = f1_score(labels, predictions, average='macro')
#   acc = accuracy_score(labels, predictions)
      
#   return {
#     'accuracy': acc,
#     'f1_macro': f1_macro,
#   }

def preprocess(text):
  if isinstance(text, str):
    words = []
    for t in text.split(" "):
      if t.startswith("@") and len(t) > 1:
        t = "@user"
      elif t.startswith("http"):
        t = "http"
      words.append(t)
    return " ".join(words)
  return ""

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
  new_text = []
  clean_text = ""
  if isinstance(text, str):
      for t in text.split(" "):
          t = '@user' if t.startswith('@') and len(t) > 1 else t
          t = 'http' if t.startswith('http') else t
          new_text.append(t)
      clean_text = " ".join(new_text)

  prompt = [*SYSTEM_MESSAGE_FOR_RHETORICAL, *EXAMPLE_FOR_RHETORICAL, {
      "role": "user",
      "content": clean_text
  }]

  return prompt

def parse_qwen_response(text: str) -> str:
    assistant_tag = "assistant\n"
    fallback_label = R_LABEL_DICT["100"]
    # print(text)
    if assistant_tag in text:
        extract_res = text.split(assistant_tag)[-1]
        match = re.search(r"\d+", extract_res)
        if match:
            choice = match.group()
            return R_LABEL_DICT.get(choice, fallback_label)
        else:
            return fallback_label
    else:
        return fallback_label


def extract_entities(nlp, text):
  doc = nlp(text)
  entities = [(ent.text, ent.label_) for ent in doc.ents]
  return entities