from Write_Neo4j.constant import *
import json
import ast
import pandas as pd

def format_csv(pk, input, label, df):
  match label:
    case "named_entities":
      df_new = extract_named_entities(input)
    case "emotion":
      df_new = extract_emotion(input)
    case "sentiment":
      df_new = extract_string(input, "sentiment")
    case "rhetorical_style":
      df_new = extract_string(input, "rhetorical_style")
    case "topic":
      df_new = extract_string(input, "topic")
    case "theme":
      df_new = extract_string(input, "theme")
    case "actor_type":
      df_new = extract_string(input, "actor_type", "username_lower")
    case _:
      df_new = pd.read_csv(input)

  df_new[pk] = df_new[pk].astype(str)

  if df is None or df.empty or pk not in df.columns:
    df = df_new
  else:
    df = pd.merge(df, df_new, on=pk, how='outer')

  df[pk] = df[pk].astype(str)

  print(f"Formatted CSV for label: {label}")
  return df

def update_node_by_batch(driver, pk, relation, properties, csv_file):
  try:
    set_parts = []
    for prop in properties:
      if prop in EMOTION_LABELS:
        set_parts.append(f"t.{prop} = CASE WHEN row.{prop} = \"1\" THEN true ELSE false END")
      elif prop in NER_LABELS:
        set_parts.append(
          f"t.{prop} = CASE WHEN row.{prop} IS NULL OR row.{prop} = \"\" THEN null ELSE row.{prop} END"
        )
      else:
        set_parts.append(f"t.{prop} = row.{prop}")

    set_clauses = ",\n".join(set_parts)
    # pk_mapping = (
    #   f"toInteger(row.{pk})" 
    #   if relation == "Tweet" 
    #   else f"row.{pk}"
    # )

    query = f"""
       CALL apoc.periodic.iterate(
        'LOAD CSV WITH HEADERS FROM "{csv_file}" AS row RETURN row', 
        'MATCH (t:{relation} {{{pk}: row.{pk}}})              
         SET {set_clauses}',
        {{batchSize: {NEO4J_UPDATE_BATCH_SIZE}, parallel: false}}
      ) 
      YIELD batches, total, timeTaken 
     RETURN batches, total, timeTaken
    """
    records = driver.execute_query(
      query,
      database_=NEO4J_DATABASE,
    )
    return records

  except Exception as e:
    print(f"Error updating nodes in batch: {e}")
    return e

def update_inactive_user(driver):
  try:
    query = f"""
      CALL apoc.periodic.iterate(
      'MATCH (n:User) WHERE n.actor_type IS NULL RETURN id(n) AS nid',
      'MATCH (n) WHERE id(n) = nid SET n.actor_type = "inactive"',
      {{batchSize: {NEO4J_UPDATE_BATCH_SIZE}, parallel: false}}
    );
      """
    records = driver.execute_query(
      query,
      database_=NEO4J_DATABASE,
    )
    return records
  except Exception as e:
    print(f"Error updating inactive users: {e}")
    return e


def extract_string(input_csv: str, label, pk="conversation_id"):
  df = pd.read_csv(input_csv)
  df[label] = df[label].str.lower()
  return df[[pk, label]]

def extract_named_entities(input_csv: str):
  df = pd.read_csv(input_csv)
  df = df[["conversation_id", "named_entities"]]

  def extract_by_label(named_entities_raw):
    bucket = {lbl: [] for lbl in NER_LABELS}
    try:
      entities = json.loads(named_entities_raw)
      if isinstance(entities, list):
        for ent in entities:
          if isinstance(ent, dict):
            label = ent.get("label")
            if label:
              label = label.lower()
            text = ent.get("text")
            if label in bucket and text:
              cleaned_text = str(text).strip()
              if cleaned_text:
                bucket[label].append(cleaned_text)
    except Exception:
      pass

    return {lbl: ", ".join(vals) if vals else None for lbl, vals in bucket.items()}

  extracted = df["named_entities"].apply(extract_by_label)

  for lbl in NER_LABELS:
    df[lbl] = extracted.apply(lambda d: d.get(lbl))

  df = df.drop(columns=["named_entities"])
  return df

def extract_emotion(input_csv: str):
  df = pd.read_csv(input_csv)
  df = df[["conversation_id", "emotions"]]

  def parse_emotion(emotion_raw):
    emotions = ast.literal_eval(emotion_raw)
    
    if isinstance(emotions, dict) and emotions:
      bucket = {lbl: emotions.get(lbl) for lbl in EMOTION_LABELS}
      dominant = max(emotions.items(), key=lambda x: x[1])[0] if emotions else None
      bucket['dominant_emotion'] = dominant
      return bucket
    
    return {lbl: None for lbl in EMOTION_LABELS} | {'dominant_emotion': None}

  extracted = df["emotions"].apply(parse_emotion)

  for lbl in EMOTION_LABELS:
    df[lbl] = extracted.apply(lambda d: True if d.get(lbl) else False)
  
  df["dominant_emotion"] = extracted.apply(lambda d: d.get('dominant_emotion'))

  df = df.drop(columns=["emotions"])
  return df

