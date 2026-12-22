"""Smoke test: connect to Neo4j using .env settings and print the server version.

Usage: python check_neo4j.py
"""

import os
from pathlib import Path

from neo4j import GraphDatabase


def load_env(path: Path):
    for line in path.read_text().splitlines():
        if line.strip() and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


if __name__ == "__main__":
    load_env(Path(__file__).resolve().parents[2] / ".env")
    with GraphDatabase.driver(
        os.environ["NEO4J_URI"], auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"])
    ) as driver:
        driver.verify_connectivity()
        record = driver.execute_query(
            "CALL dbms.components() YIELD name, versions, edition RETURN name, versions[0] AS version, edition"
        ).records[0]
        print(f"Connected: {record['name']} {record['version']} ({record['edition']})")
        apoc = driver.execute_query("RETURN apoc.version() AS v").records[0]["v"]
        print(f"APOC: {apoc}")
