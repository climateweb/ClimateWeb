import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

RHETORICAL_UPDATE_BATCH_SIZE = int(os.getenv("RHETORICAL_UPDATE_BATCH_SIZE"), 0)
TWEET_FILE_PATH = os.getenv("TWEET_FILE_PATH")
TWEET_OUTPUT_FILE_PATH = os.getenv("TWEET_OUTPUT_FILE_PATH")
