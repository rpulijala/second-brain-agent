import logging
from datetime import datetime
from typing import Optional
from contextlib import contextmanager

from neo4j import GraphDatabase, Driver
from pydantic import BaseModel

from backend.config import get_settings

logger = logging.getLogger(__name__)


class Entity(BaseModel):
    name: str
    type: str  # Concept, Tool, Person, Practice, Topic
    description: str
    source: Optional[str] = None


class Relationship(BaseModel):
    source_entity: str
    target_entity: str
    relationship_type: str
    strength: int  # 1-5
    context: Optional[str] = None


class Source(BaseModel):
    url_or_path: str
    source_type: str  # markdown, youtube
    ingested_at: Optional[datetime] = None


class Neo4jClient:
    """Neo4j connection and CRUD operations for the knowledge graph."""
    
    def __init__(self):
        settings = get_settings()
        self._driver: Optional[Driver] = None
        self._uri = settings.neo4j_uri
        self._user = settings.neo4j_user
        self._password = settings.neo4j_password
    
    def connect(self) -> None:
        """Establish connection to Neo4j."""
        if self._driver is None:
            self._driver = GraphDatabase.driver(
                self._uri,
                auth=(self._user, self._password)
            )
            logger.info(f"Connected to Neo4j at {self._uri}")
    
    def close(self) -> None:
        """Close the Neo4j connection."""
        if self._driver:
            self._driver.close()
            self._driver = None
            logger.info("Neo4j connection closed")
    
    @contextmanager
    def session(self):
        """Context manager for Neo4j sessions."""
        self.connect()
        session = self._driver.session()
        try:
            yield session
        finally:
            session.close()
    
    def verify_connection(self) -> bool:
        """Verify that the connection to Neo4j is working."""
        try:
            with self.session() as session:
                result = session.run("RETURN 1 AS test")
                return result.single()["test"] == 1
        except Exception as e:
            logger.error(f"Neo4j connection verification failed: {e}")
            return False
    
    def create_constraints(self) -> None:
        """Create uniqueness constraints for the graph schema."""
        constraints = [
            "CREATE CONSTRAINT entity_name IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE",
            "CREATE CONSTRAINT source_path IF NOT EXISTS FOR (s:Source) REQUIRE s.url_or_path IS UNIQUE",
        ]
        with self.session() as session:
            for constraint in constraints:
                try:
                    session.run(constraint)
                    logger.info(f"Created constraint: {constraint[:50]}...")
                except Exception as e:
                    logger.debug(f"Constraint may already exist: {e}")
    
    def create_entity(self, entity: Entity) -> dict:
        """Create or merge an entity node."""
        query = """
        MERGE (e:Entity {name: $name})
        ON CREATE SET 
            e.type = $type,
            e.description = $description,
            e.source = $source,
            e.created_at = datetime()
        ON MATCH SET
            e.type = $type,
            e.description = CASE WHEN size($description) > size(e.description) 
                            THEN $description ELSE e.description END
        RETURN e {.*} AS entity
        """
        with self.session() as session:
            result = session.run(
                query,
                name=entity.name.lower().strip(),
                type=entity.type,
                description=entity.description,
                source=entity.source
            )
            record = result.single()
            logger.debug(f"Created/merged entity: {entity.name}")
            return record["entity"] if record else {}
    
    def create_relationship(self, relationship: Relationship) -> dict:
        """Create or merge a relationship between entities."""
        query = """
        MATCH (source:Entity {name: $source_name})
        MATCH (target:Entity {name: $target_name})
        MERGE (source)-[r:RELATES_TO {type: $rel_type}]->(target)
        ON CREATE SET 
            r.strength = $strength,
            r.context = $context,
            r.created_at = datetime()
        ON MATCH SET
            r.strength = CASE WHEN $strength > r.strength THEN $strength ELSE r.strength END
        RETURN type(r) AS relationship, r.strength AS strength
        """
        with self.session() as session:
            result = session.run(
                query,
                source_name=relationship.source_entity.lower().strip(),
                target_name=relationship.target_entity.lower().strip(),
                rel_type=relationship.relationship_type,
                strength=relationship.strength,
                context=relationship.context
            )
            record = result.single()
            logger.debug(f"Created/merged relationship: {relationship.source_entity} -> {relationship.target_entity}")
            return {"relationship": record["relationship"], "strength": record["strength"]} if record else {}
    
    def create_source(self, source: Source) -> dict:
        """Create or merge a source node."""
        query = """
        MERGE (s:Source {url_or_path: $url_or_path})
        ON CREATE SET 
            s.type = $source_type,
            s.ingested_at = datetime()
        RETURN s {.*} AS source
        """
        with self.session() as session:
            result = session.run(
                query,
                url_or_path=source.url_or_path,
                source_type=source.source_type
            )
            record = result.single()
            logger.debug(f"Created/merged source: {source.url_or_path}")
            return record["source"] if record else {}
    
    def link_entity_to_source(self, entity_name: str, source_path: str) -> None:
        """Create EXTRACTED_FROM relationship between entity and source."""
        query = """
        MATCH (e:Entity {name: $entity_name})
        MATCH (s:Source {url_or_path: $source_path})
        MERGE (e)-[:EXTRACTED_FROM]->(s)
        """
        with self.session() as session:
            session.run(
                query,
                entity_name=entity_name.lower().strip(),
                source_path=source_path
            )
    
    def source_exists(self, url_or_path: str) -> bool:
        """Check if a source has already been ingested."""
        query = """
        MATCH (s:Source {url_or_path: $url_or_path})
        RETURN count(s) > 0 AS exists
        """
        with self.session() as session:
            result = session.run(query, url_or_path=url_or_path)
            record = result.single()
            return record["exists"] if record else False
    
    def get_entity(self, name: str) -> Optional[dict]:
        """Get an entity by name."""
        query = """
        MATCH (e:Entity {name: $name})
        RETURN e {.*} AS entity
        """
        with self.session() as session:
            result = session.run(query, name=name.lower().strip())
            record = result.single()
            return record["entity"] if record else None
    
    def search_entities(self, search_term: str, limit: int = 10) -> list[dict]:
        """Search entities by name (case-insensitive partial match)."""
        query = """
        MATCH (e:Entity)
        WHERE toLower(e.name) CONTAINS toLower($search_term)
           OR toLower(e.description) CONTAINS toLower($search_term)
        RETURN e {.*} AS entity
        LIMIT $limit
        """
        with self.session() as session:
            result = session.run(query, search_term=search_term, limit=limit)
            return [record["entity"] for record in result]
    
    def get_connected_entities(self, entity_name: str, hops: int = 2) -> list[dict]:
        """Get entities connected within N hops."""
        query = """
        MATCH (start:Entity {name: $name})
        MATCH path = (start)-[*1..$hops]-(connected:Entity)
        WHERE connected <> start
        WITH DISTINCT connected, min(length(path)) AS distance
        RETURN connected {.*, distance: distance} AS entity
        ORDER BY distance
        LIMIT 50
        """
        # Neo4j doesn't support parameterized hop counts, so we use string formatting safely
        query = query.replace("$hops", str(min(max(1, hops), 5)))
        
        with self.session() as session:
            result = session.run(query, name=entity_name.lower().strip())
            return [record["entity"] for record in result]
    
    def get_relationships_for_entity(self, entity_name: str) -> list[dict]:
        """Get all relationships for an entity."""
        query = """
        MATCH (e:Entity {name: $name})-[r:RELATES_TO]-(other:Entity)
        RETURN e.name AS source, 
               type(r) AS rel_type, 
               r.type AS relationship_type,
               r.strength AS strength,
               other.name AS target,
               other.type AS target_type
        """
        with self.session() as session:
            result = session.run(query, name=entity_name.lower().strip())
            return [dict(record) for record in result]
    
    def get_isolated_entities(self, max_connections: int = 2) -> list[dict]:
        """Find entities with few connections (potential knowledge gaps)."""
        query = """
        MATCH (e:Entity)
        OPTIONAL MATCH (e)-[r:RELATES_TO]-()
        WITH e, count(r) AS connection_count
        WHERE connection_count <= $max_connections
        RETURN e {.*, connection_count: connection_count} AS entity
        ORDER BY connection_count ASC
        """
        with self.session() as session:
            result = session.run(query, max_connections=max_connections)
            return [record["entity"] for record in result]
    
    def get_all_entities(self) -> list[dict]:
        """Get all entities in the graph."""
        query = """
        MATCH (e:Entity)
        RETURN e {.*} AS entity
        ORDER BY e.name
        """
        with self.session() as session:
            result = session.run(query)
            return [record["entity"] for record in result]
    
    def get_graph_stats(self) -> dict:
        """Get statistics about the knowledge graph."""
        query = """
        MATCH (e:Entity)
        WITH count(e) AS entity_count
        MATCH ()-[r:RELATES_TO]->()
        WITH entity_count, count(r) AS relationship_count
        MATCH (s:Source)
        RETURN entity_count, relationship_count, count(s) AS source_count
        """
        with self.session() as session:
            result = session.run(query)
            record = result.single()
            if record:
                return {
                    "entity_count": record["entity_count"],
                    "relationship_count": record["relationship_count"],
                    "source_count": record["source_count"]
                }
            return {"entity_count": 0, "relationship_count": 0, "source_count": 0}
    
    def get_entity_type_distribution(self) -> dict:
        """Get count of entities by type."""
        query = """
        MATCH (e:Entity)
        RETURN e.type AS type, count(e) AS count
        ORDER BY count DESC
        """
        with self.session() as session:
            result = session.run(query)
            return {record["type"]: record["count"] for record in result}
    
    def clear_all(self) -> None:
        """Clear all nodes and relationships. Use with caution!"""
        query = "MATCH (n) DETACH DELETE n"
        with self.session() as session:
            session.run(query)
            logger.warning("Cleared all data from Neo4j")


# Singleton instance
_client: Optional[Neo4jClient] = None


def get_neo4j_client() -> Neo4jClient:
    """Get or create the Neo4j client singleton."""
    global _client
    if _client is None:
        _client = Neo4jClient()
    return _client
