from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from Tweet_Node_Extension.Sentiment_Topic_Modeling.community_detection.src.gds import get_versions
from Tweet_Node_Extension.Sentiment_Topic_Modeling.community_detection.src.neo4j_client import close_driver, get_driver
from Tweet_Node_Extension.Sentiment_Topic_Modeling.community_detection.src.utils import load_settings


def main() -> None:
    settings = load_settings()
    neo4j_settings = settings.get("neo4j", {})

    driver, config = get_driver()
    database = neo4j_settings.get("database") or config.database

    db_version, gds_version = get_versions(driver, database)
    print(f"Connected to: {db_version}")
    print(f"GDS version: {gds_version}")
    print(f"Database: {database}")

    close_driver(driver)


if __name__ == "__main__":
    main()
