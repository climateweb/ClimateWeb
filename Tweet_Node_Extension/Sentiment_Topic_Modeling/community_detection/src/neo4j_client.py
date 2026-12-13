from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv
from neo4j import GraphDatabase


@dataclass
class Neo4jConfig:
    uri: str
    user: str
    password: str
    database: str
    encrypted: bool


def load_config() -> Neo4jConfig:
    load_dotenv()
    uri = os.getenv("NEO4J_URI", "neo4j://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "")
    database = os.getenv("NEO4J_DATABASE", "neo4j")
    encrypted = os.getenv("NEO4J_ENCRYPTED", "false").lower() == "true"
    return Neo4jConfig(
        uri=uri,
        user=user,
        password=password,
        database=database,
        encrypted=encrypted,
    )


def get_driver(config: Optional[Neo4jConfig] = None):
    if config is None:
        config = load_config()
    driver = GraphDatabase.driver(
        config.uri,
        auth=(config.user, config.password),
        encrypted=config.encrypted,
    )
    return driver, config


def close_driver(driver) -> None:
    if driver is not None:
        driver.close()
