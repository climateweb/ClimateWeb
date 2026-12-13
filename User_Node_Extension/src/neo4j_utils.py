from __future__ import annotations

from typing import Any, Dict, Iterable, Iterator, List, Optional

from neo4j import Driver, GraphDatabase

from master.User_Node_Extension.config import Neo4jConfig


_driver: Optional[Driver] = None
_config: Optional[Neo4jConfig] = None


def get_driver(
    uri: Optional[str] = None,
    user: Optional[str] = None,
    password: Optional[str] = None,
    neo4j_config: Optional[Neo4jConfig] = None,
) -> Driver:
    """
    Lazily instantiate and cache the Neo4j driver.
    Override connection details if necessary for tests.
    """
    global _driver, _config
    
    # Initialize config if provided
    if neo4j_config is not None:
        _config = neo4j_config
    elif _config is None:
        _config = Neo4jConfig()
    
    if _driver is None:
        _driver = GraphDatabase.driver(
            uri or _config.uri,
            auth=(user or _config.user, password or _config.password),
        )
    return _driver


def close_driver() -> None:
    global _driver
    if _driver is not None:
        _driver.close()
        _driver = None


def run_cypher_query(
    query: str, 
    params: Optional[Dict[str, Any]] = None, 
    database: Optional[str] = None,
    neo4j_config: Optional[Neo4jConfig] = None,
) -> List[Dict[str, Any]]:
    """
    Execute a Cypher query and return a list of dictionaries.
    """
    driver = get_driver(neo4j_config=neo4j_config)
    
    # Get config
    cfg = neo4j_config or _config or Neo4jConfig()
    database = database or cfg.database
    
    session_kwargs = {"database": database} if database else {}
    with driver.session(**session_kwargs) as session:
        result = session.run(query, params or {})
        return [record.data() for record in result]


def stream_cypher_query(
    query: str,
    params: Optional[Dict[str, Any]] = None,
    database: Optional[str] = None,
    batch_size: Optional[int] = None,
    neo4j_config: Optional[Neo4jConfig] = None,
) -> Iterator[List[Dict[str, Any]]]:
    """
    Stream query results in batches - NOT USED for stratified sampling.
    The stratified query returns all 1,000 users at once.
    """
    driver = get_driver(neo4j_config=neo4j_config)
    
    # Get config
    cfg = neo4j_config or _config or Neo4jConfig()
    batch_size = batch_size or cfg.fetch_batch_size
    database = database or cfg.database
    
    session_kwargs = {"database": database} if database else {}

    offset = 0
    with driver.session(**session_kwargs) as session:
        while True:
            # Add SKIP and LIMIT for pagination
            paginated_query = f"{query} SKIP {offset} LIMIT {batch_size}"
            result = session.run(paginated_query, params or {})
            
            batch = [record.data() for record in result]
            if not batch:
                break
                
            yield batch
            offset += batch_size


def batch_update_nodes(
    rows: Iterable[Dict[str, Any]],
    cypher_template: str,
    chunk_size: int = 500,
    database: Optional[str] = None,
    neo4j_config: Optional[Neo4jConfig] = None,
) -> None:
    """
    Push updates back into Neo4j using batched UNWIND queries.
    """
    driver = get_driver(neo4j_config=neo4j_config)
    
    # Get config
    cfg = neo4j_config or _config or Neo4jConfig()
    database = database or cfg.database
    
    session_kwargs = {"database": database} if database else {}

    with driver.session(**session_kwargs) as session:
        for chunk in _chunk(rows, chunk_size):
            session.run(cypher_template, {"rows": chunk})


def _chunk(iterable: Iterable[Dict[str, Any]], size: int) -> Iterator[List[Dict[str, Any]]]:
    """
    Yield successive size-sized chunks from iterable.
    """
    batch: List[Dict[str, Any]] = []
    for item in iterable:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch