from neo4j import GraphDatabase

from constant import *


INDEX_QUERIES = [
  """
  CREATE INDEX user_isBroker IF NOT EXISTS
  FOR (u:User) ON (u.isBroker)
  """,
  """
  CREATE INDEX user_actor IF NOT EXISTS
  FOR (u:User) ON (u.actor_type)
  """,
  """
  CREATE INDEX user_comm IF NOT EXISTS
  FOR (u:User) ON (u.communityId)
  """,
]

RESET_QUERY = """
MATCH (u:User {isBroker:true})
SET
  u.broker_rep = 0,
  u.broker_gate = 0,
  u.broker_itin = 0,
  u.broker_liai = 0,
  u.broker_coord = 0,
  u.broker_total = 0,
  u.broker_rep_r = 0.0,
  u.broker_gate_r = 0.0,
  u.broker_itin_r = 0.0,
  u.broker_liai_r = 0.0,
  u.broker_coord_r = 0.0,
  u.dominant_broker_type = null,
  u.broker_rep_actor = 0,
  u.broker_gate_actor = 0,
  u.broker_itin_actor = 0,
  u.broker_liai_actor = 0,
  u.broker_coord_actor = 0,
  u.broker_total_actor = 0,
  u.broker_rep_actor_r = 0.0,
  u.broker_gate_actor_r = 0.0,
  u.broker_itin_actor_r = 0.0,
  u.broker_liai_actor_r = 0.0,
  u.broker_coord_actor_r = 0.0,
  u.dom_broker_actor = null,
  u.broker_rep_comm = 0,
  u.broker_gate_comm = 0,
  u.broker_itin_comm = 0,
  u.broker_liai_comm = 0,
  u.broker_coord_comm = 0,
  u.broker_total_comm = 0,
  u.broker_rep_comm_r = 0.0,
  u.broker_gate_comm_r = 0.0,
  u.broker_itin_comm_r = 0.0,
  u.broker_liai_comm_r = 0.0,
  u.broker_coord_comm_r = 0.0,
  u.dom_broker_comm = null
"""

QUERY_COMMUNITY_COUNTS = """
MATCH (i:User)-[:INTERACTS]->(j:User {isBroker:true})-[:INTERACTS]->(k:User)
WHERE i <> j AND j <> k AND i <> k
  AND i.communityId IS NOT NULL
  AND j.communityId IS NOT NULL
  AND k.communityId IS NOT NULL
WITH i,j,k,
     i.communityId AS si,
     j.communityId AS sj,
     k.communityId AS sk
WITH j,
     CASE
       WHEN si = sj AND sj = sk THEN 'Coordinator'
       WHEN si = sj AND sj <> sk THEN 'Representative'
       WHEN si <> sj AND sj = sk THEN 'Gatekeeper'
       WHEN si = sk AND sj <> si THEN 'Itinerant'
       WHEN si <> sj AND sj <> sk AND si <> sk THEN 'Liaison'
       ELSE 'Other'
     END AS t
WHERE t <> 'Other'
WITH j, t, count(*) AS c
SET
  j.broker_rep   = coalesce(j.broker_rep, 0)   + CASE WHEN t='Representative' THEN c ELSE 0 END,
  j.broker_gate  = coalesce(j.broker_gate, 0)  + CASE WHEN t='Gatekeeper'     THEN c ELSE 0 END,
  j.broker_itin  = coalesce(j.broker_itin, 0)  + CASE WHEN t='Itinerant'      THEN c ELSE 0 END,
  j.broker_liai  = coalesce(j.broker_liai, 0)  + CASE WHEN t='Liaison'        THEN c ELSE 0 END,
  j.broker_coord = coalesce(j.broker_coord, 0) + CASE WHEN t='Coordinator'    THEN c ELSE 0 END
"""

QUERY_COMMUNITY_RATIOS = """
MATCH (u:User {isBroker:true})
WITH u,
     (
       coalesce(u.broker_rep,0) +
       coalesce(u.broker_gate,0) +
       coalesce(u.broker_itin,0) +
       coalesce(u.broker_liai,0) +
       coalesce(u.broker_coord,0)
     ) AS total
SET
  u.broker_total = total,
  u.broker_rep_r   = CASE WHEN total>0 THEN coalesce(u.broker_rep,0)*1.0/total ELSE 0 END,
  u.broker_gate_r  = CASE WHEN total>0 THEN coalesce(u.broker_gate,0)*1.0/total ELSE 0 END,
  u.broker_itin_r  = CASE WHEN total>0 THEN coalesce(u.broker_itin,0)*1.0/total ELSE 0 END,
  u.broker_liai_r  = CASE WHEN total>0 THEN coalesce(u.broker_liai,0)*1.0/total ELSE 0 END,
  u.broker_coord_r = CASE WHEN total>0 THEN coalesce(u.broker_coord,0)*1.0/total ELSE 0 END
"""

QUERY_COMMUNITY_DOMINANT = """
MATCH (u:User {isBroker:true})
WITH u,
[
  {t:'Representative', v:coalesce(u.broker_rep_r,0.0)},
  {t:'Gatekeeper',     v:coalesce(u.broker_gate_r,0.0)},
  {t:'Itinerant',      v:coalesce(u.broker_itin_r,0.0)},
  {t:'Liaison',        v:coalesce(u.broker_liai_r,0.0)},
  {t:'Coordinator',    v:coalesce(u.broker_coord_r,0.0)}
] AS xs
UNWIND xs AS x
WITH u, x
ORDER BY x.v DESC
WITH u, collect(x)[0] AS top
SET u.dominant_broker_type = top.t
"""

QUERY_ACTOR_COUNTS = """
MATCH (i:User)-[:INTERACTS]->(j:User {isBroker:true})-[:INTERACTS]->(k:User)
WHERE i<>j AND j<>k AND i<>k
  AND i.actor_type IS NOT NULL
  AND j.actor_type IS NOT NULL
  AND k.actor_type IS NOT NULL
WITH i,j,k,
     i.actor_type AS si,
     j.actor_type AS sj,
     k.actor_type AS sk
WITH j,
CASE
 WHEN si = sj AND sj = sk THEN 'Coordinator'
 WHEN si = sj AND sj <> sk THEN 'Representative'
 WHEN si <> sj AND sj = sk THEN 'Gatekeeper'
 WHEN si = sk AND sj <> si THEN 'Itinerant'
 WHEN si <> sj AND sj <> sk AND si <> sk THEN 'Liaison'
 ELSE 'Other'
END AS t
WHERE t <> 'Other'
WITH j,t,count(*) AS c
SET
 j.broker_rep_actor   = coalesce(j.broker_rep_actor, 0)   + CASE WHEN t='Representative' THEN c ELSE 0 END,
 j.broker_gate_actor  = coalesce(j.broker_gate_actor, 0)  + CASE WHEN t='Gatekeeper'     THEN c ELSE 0 END,
 j.broker_itin_actor  = coalesce(j.broker_itin_actor, 0)  + CASE WHEN t='Itinerant'      THEN c ELSE 0 END,
 j.broker_liai_actor  = coalesce(j.broker_liai_actor, 0)  + CASE WHEN t='Liaison'        THEN c ELSE 0 END,
 j.broker_coord_actor = coalesce(j.broker_coord_actor, 0) + CASE WHEN t='Coordinator'    THEN c ELSE 0 END
"""

QUERY_ACTOR_RATIOS = """
MATCH (u:User {isBroker:true})
WITH u,
 (
   coalesce(u.broker_rep_actor,0) +
   coalesce(u.broker_gate_actor,0) +
   coalesce(u.broker_itin_actor,0) +
   coalesce(u.broker_liai_actor,0) +
   coalesce(u.broker_coord_actor,0)
 ) AS total
SET
 u.broker_total_actor = total,
 u.broker_rep_actor_r   = CASE WHEN total>0 THEN coalesce(u.broker_rep_actor,0)*1.0/total ELSE 0 END,
 u.broker_gate_actor_r  = CASE WHEN total>0 THEN coalesce(u.broker_gate_actor,0)*1.0/total ELSE 0 END,
 u.broker_itin_actor_r  = CASE WHEN total>0 THEN coalesce(u.broker_itin_actor,0)*1.0/total ELSE 0 END,
 u.broker_liai_actor_r  = CASE WHEN total>0 THEN coalesce(u.broker_liai_actor,0)*1.0/total ELSE 0 END,
 u.broker_coord_actor_r = CASE WHEN total>0 THEN coalesce(u.broker_coord_actor,0)*1.0/total ELSE 0 END
"""

QUERY_ACTOR_DOMINANT = """
MATCH (u:User {isBroker:true})
WITH u,
[
 {t:'Representative',v:coalesce(u.broker_rep_actor_r,0.0)},
 {t:'Gatekeeper',v:coalesce(u.broker_gate_actor_r,0.0)},
 {t:'Itinerant',v:coalesce(u.broker_itin_actor_r,0.0)},
 {t:'Liaison',v:coalesce(u.broker_liai_actor_r,0.0)},
 {t:'Coordinator',v:coalesce(u.broker_coord_actor_r,0.0)}
] AS xs
UNWIND xs AS x
WITH u,x
ORDER BY x.v DESC
WITH u,collect(x)[0] AS top
SET u.dom_broker_actor = top.t
"""

QUERY_COMM_COUNTS_2 = """
MATCH (i:User)-[:INTERACTS]->(j:User {isBroker:true})-[:INTERACTS]->(k:User)
WHERE i<>j AND j<>k AND i<>k
  AND i.communityId IS NOT NULL
  AND j.communityId IS NOT NULL
  AND k.communityId IS NOT NULL
WITH i,j,k,
     i.communityId AS si,
     j.communityId AS sj,
     k.communityId AS sk
WITH j,
CASE
 WHEN si = sj AND sj = sk THEN 'Coordinator'
 WHEN si = sj AND sj <> sk THEN 'Representative'
 WHEN si <> sj AND sj = sk THEN 'Gatekeeper'
 WHEN si = sk AND sj <> si THEN 'Itinerant'
 WHEN si <> sj AND sj <> sk AND si <> sk THEN 'Liaison'
 ELSE 'Other'
END AS t
WHERE t <> 'Other'
WITH j,t,count(*) AS c
SET
 j.broker_rep_comm   = coalesce(j.broker_rep_comm, 0)   + CASE WHEN t='Representative' THEN c ELSE 0 END,
 j.broker_gate_comm  = coalesce(j.broker_gate_comm, 0)  + CASE WHEN t='Gatekeeper'     THEN c ELSE 0 END,
 j.broker_itin_comm  = coalesce(j.broker_itin_comm, 0)  + CASE WHEN t='Itinerant'      THEN c ELSE 0 END,
 j.broker_liai_comm  = coalesce(j.broker_liai_comm, 0)  + CASE WHEN t='Liaison'        THEN c ELSE 0 END,
 j.broker_coord_comm = coalesce(j.broker_coord_comm, 0) + CASE WHEN t='Coordinator'    THEN c ELSE 0 END
"""

QUERY_COMM_RATIOS_2 = """
MATCH (u:User {isBroker:true})
WITH u,
 (
  coalesce(u.broker_rep_comm, 0) +
  coalesce(u.broker_gate_comm, 0) +
  coalesce(u.broker_itin_comm, 0) +
  coalesce(u.broker_liai_comm, 0) +
  coalesce(u.broker_coord_comm, 0)
 ) AS total
SET
 u.broker_total_comm = total,
 u.broker_rep_comm_r   = CASE WHEN total>0 THEN coalesce(u.broker_rep_comm,0)*1.0/total ELSE 0 END,
 u.broker_gate_comm_r  = CASE WHEN total>0 THEN coalesce(u.broker_gate_comm,0)*1.0/total ELSE 0 END,
 u.broker_itin_comm_r  = CASE WHEN total>0 THEN coalesce(u.broker_itin_comm,0)*1.0/total ELSE 0 END,
 u.broker_liai_comm_r  = CASE WHEN total>0 THEN coalesce(u.broker_liai_comm,0)*1.0/total ELSE 0 END,
 u.broker_coord_comm_r = CASE WHEN total>0 THEN coalesce(u.broker_coord_comm,0)*1.0/total ELSE 0 END
"""

QUERY_COMM_DOMINANT_2 = """
MATCH (u:User {isBroker:true})
WITH u,
[
 {t:'Representative',v:coalesce(u.broker_rep_comm_r,0.0)},
 {t:'Gatekeeper',v:coalesce(u.broker_gate_comm_r,0.0)},
 {t:'Itinerant',v:coalesce(u.broker_itin_comm_r,0.0)},
 {t:'Liaison',v:coalesce(u.broker_liai_comm_r,0.0)},
 {t:'Coordinator',v:coalesce(u.broker_coord_comm_r,0.0)}
] AS xs
UNWIND xs AS x
WITH u,x
ORDER BY x.v DESC
WITH u,collect(x)[0] AS top
SET u.dom_broker_comm = top.t
"""

QUERY_TOP30 = """
MATCH (u:User {isBroker:true})
RETURN u.username AS username,
       u.broker_total AS broker_total,
       u.dominant_broker_type AS dominant_broker_type,
       u.broker_rep_r AS broker_rep_r,
       u.broker_gate_r AS broker_gate_r,
       u.broker_itin_r AS broker_itin_r,
       u.broker_liai_r AS broker_liai_r,
       u.broker_coord_r AS broker_coord_r
ORDER BY u.broker_total DESC
LIMIT 30
"""

QUERY_DIST = """
MATCH (u:User {isBroker:true})
RETURN u.dominant_broker_type AS type,
       count(*) AS n
ORDER BY n DESC
"""

QUERY_COMPARE_SUMMARY = """
MATCH (u:User {isBroker:true})
RETURN
 count(u) AS total,
 sum(CASE WHEN u.dom_broker_actor = u.dom_broker_comm THEN 1 ELSE 0 END) AS same,
 sum(CASE WHEN u.dom_broker_actor <> u.dom_broker_comm THEN 1 ELSE 0 END) AS diff
"""

QUERY_COMPARE_MATRIX = """
MATCH (u:User {isBroker:true})
RETURN
 u.dom_broker_actor AS actor_type,
 u.dom_broker_comm  AS comm_type,
 count(*) AS n
ORDER BY n DESC
"""

QUERY_COMPARE_TOP = """
MATCH (u:User {isBroker:true})
RETURN
 u.username AS username,
 u.actor_type AS actor_type,
 u.communityId AS communityId,
 u.dom_broker_actor AS dom_broker_actor,
 u.dom_broker_comm AS dom_broker_comm,
 u.broker_total_actor AS broker_total_actor,
 u.broker_total_comm AS broker_total_comm
ORDER BY u.broker_total_actor DESC
LIMIT 30
"""


def _run_write_query(session, query: str, name: str):
  session.run(query).consume()
  print(f"[DONE] {name}")


def _run_read_query(session, query: str, name: str):
  records = [record.data() for record in session.run(query)]
  print(f"\n=== {name} ({len(records)} rows) ===")
  for row in records:
    print(row)


def main():
  if not NEO4J_URI or not NEO4J_USER or not NEO4J_PASS:
    raise ValueError("Missing Neo4j connection env vars: NEO4J_URI, NEO4J_USER, NEO4J_PASS")

  driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))
  try:
    with driver.session(database=NEO4J_DATABASE) if NEO4J_DATABASE else driver.session() as session:
      for index_query in INDEX_QUERIES:
        _run_write_query(session, index_query, "create index")

      _run_write_query(session, RESET_QUERY, "reset broker fields")

      _run_write_query(session, QUERY_COMMUNITY_COUNTS, "community-role counting")
      _run_write_query(session, QUERY_COMMUNITY_RATIOS, "community-role ratios")
      _run_write_query(session, QUERY_COMMUNITY_DOMINANT, "community dominant type")

      _run_write_query(session, QUERY_ACTOR_COUNTS, "actor-role counting")
      _run_write_query(session, QUERY_ACTOR_RATIOS, "actor-role ratios")
      _run_write_query(session, QUERY_ACTOR_DOMINANT, "actor dominant type")

      _run_write_query(session, QUERY_COMM_COUNTS_2, "community-role counting (compare set)")
      _run_write_query(session, QUERY_COMM_RATIOS_2, "community-role ratios (compare set)")
      _run_write_query(session, QUERY_COMM_DOMINANT_2, "community dominant type (compare set)")

      _run_read_query(session, QUERY_TOP30, "Top 30 brokers")
      _run_read_query(session, QUERY_DIST, "Dominant type distribution")
      _run_read_query(session, QUERY_COMPARE_SUMMARY, "Actor vs Community dominant summary")
      _run_read_query(session, QUERY_COMPARE_MATRIX, "Actor vs Community confusion")
      _run_read_query(session, QUERY_COMPARE_TOP, "Top 30 comparison")
  finally:
    driver.close()


if __name__ == "__main__":
  main()