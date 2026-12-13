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
USER_PROFILE_PARQUET_FILE = os.getenv("USER_PROFILE_PARQUET_FILE")
USER_COMMUNITY_CSV_FILE = os.getenv("USER_COMMUNITY_CSV_FILE")
COMMUNITY_CSV_FILE = os.getenv("COMMUNITY_CSV_FILE")