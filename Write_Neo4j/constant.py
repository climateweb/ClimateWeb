import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

NEO4J_URI  = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USER")
NEO4J_PASS = os.getenv("NEO4J_PASS")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE")
NEO4J_UPDATE_BATCH_SIZE = int(os.getenv("NEO4J_UPDATE_BATCH_SIZE", "1000"))
TWEET_OUTPUT_NER = os.getenv("TWEET_OUTPUT_NER")
TWEET_OUTPUT_RHETORICAL = os.getenv("TWEET_OUTPUT_RHETORICAL")
TWEET_OUTPUT_SENTIMENT = os.getenv("TWEET_OUTPUT_SENTIMENT")
TWEET_OUTPUT_EMOTION = os.getenv("TWEET_OUTPUT_EMOTION")
TWEET_OUTPUT_TOPIC = os.getenv("TWEET_OUTPUT_TOPIC")
TWEET_LABEL_RELATION_MAPPING = [
    (TWEET_OUTPUT_TOPIC, "topic"),
    (TWEET_OUTPUT_TOPIC, "theme"),
    (TWEET_OUTPUT_SENTIMENT, "sentiment"),
    (TWEET_OUTPUT_EMOTION, "emotion"),
    (TWEET_OUTPUT_RHETORICAL, "rhetorical_style"),
    (TWEET_OUTPUT_NER, "named_entities"),
]
TWEET_EXT_INPUT_FILE = os.getenv("TWEET_EXT_INPUT_FILE")
USER_OUTPUT = os.getenv("USER_OUTPUT")
USER_LABEL_RELATION_MAPPING = [
    (USER_OUTPUT, "actor_type"),
]
USER_EXT_INPUT_FILE = os.getenv("USER_EXT_INPUT_FILE")
NER_LABELS = [
    "ordinal", "quantity", "percent", "money", "cardinal", "date", "time",
    "event", "fac", "gpe", "norp", "loc", "language", "law", "org",
    "person", "product", "work_of_art",
]
EMOTION_LABELS = [
    "anger", "anticipation", "disgust", "fear", "joy", "love",
    "optimism", "pessimism", "sadness", "surprise", "trust",
]