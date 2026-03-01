import logging
from typing import Optional

from backend.graph.neo4j_client import get_neo4j_client, Neo4jClient

logger = logging.getLogger(__name__)


class GraphTraversal:
    """Graph traversal logic for knowledge queries."""
    
    def __init__(self, client: Optional[Neo4jClient] = None):
        self.client = client or get_neo4j_client()
    
    def find_related_knowledge(
        self, 
        entity_names: list[str], 
        max_hops: int = 2
    ) -> dict:
        """
        Given a list of entity names, find all related knowledge.
        Returns entities and their relationships.
        """
        all_entities = []
        all_relationships = []
        seen_entities = set()
        
        for name in entity_names:
            # Get the entity itself
            entity = self.client.get_entity(name)
            if entity and entity.get("name") not in seen_entities:
                all_entities.append(entity)
                seen_entities.add(entity.get("name"))
            
            # Get connected entities
            connected = self.client.get_connected_entities(name, hops=max_hops)
            for ent in connected:
                if ent.get("name") not in seen_entities:
                    all_entities.append(ent)
                    seen_entities.add(ent.get("name"))
            
            # Get relationships
            rels = self.client.get_relationships_for_entity(name)
            all_relationships.extend(rels)
        
        # Deduplicate relationships
        unique_rels = []
        seen_rels = set()
        for rel in all_relationships:
            key = (rel.get("source"), rel.get("target"), rel.get("relationship_type"))
            if key not in seen_rels:
                unique_rels.append(rel)
                seen_rels.add(key)
        
        logger.info(f"Found {len(all_entities)} entities and {len(unique_rels)} relationships")
        return {
            "entities": all_entities,
            "relationships": unique_rels
        }
    
    def find_path_between(
        self, 
        source_name: str, 
        target_name: str, 
        max_hops: int = 4
    ) -> list[dict]:
        """Find the shortest path between two entities."""
        query = """
        MATCH path = shortestPath(
            (source:Entity {name: $source})-[*1..$max_hops]-(target:Entity {name: $target})
        )
        RETURN [node IN nodes(path) | node {.*}] AS path_nodes,
               [rel IN relationships(path) | type(rel) + ': ' + coalesce(rel.type, '')] AS path_rels
        """
        query = query.replace("$max_hops", str(min(max(1, max_hops), 6)))
        
        with self.client.session() as session:
            result = session.run(
                query,
                source=source_name.lower().strip(),
                target=target_name.lower().strip()
            )
            record = result.single()
            if record:
                return {
                    "nodes": record["path_nodes"],
                    "relationships": record["path_rels"]
                }
            return {"nodes": [], "relationships": []}
    
    def get_knowledge_neighborhood(
        self, 
        entity_name: str, 
        depth: int = 1
    ) -> dict:
        """Get the immediate neighborhood of an entity for visualization."""
        query = """
        MATCH (center:Entity {name: $name})
        OPTIONAL MATCH (center)-[r:RELATES_TO]-(neighbor:Entity)
        RETURN center {.*} AS center,
               collect(DISTINCT {
                   entity: neighbor {.*},
                   relationship: r.type,
                   strength: r.strength
               }) AS neighbors
        """
        with self.client.session() as session:
            result = session.run(query, name=entity_name.lower().strip())
            record = result.single()
            if record:
                return {
                    "center": record["center"],
                    "neighbors": [n for n in record["neighbors"] if n.get("entity")]
                }
            return {"center": None, "neighbors": []}
    
    def find_bridges(self, entity_name: str) -> list[dict]:
        """
        Find entities that act as bridges between the given entity
        and other clusters of knowledge.
        """
        query = """
        MATCH (start:Entity {name: $name})-[:RELATES_TO]-(bridge:Entity)-[:RELATES_TO]-(distant:Entity)
        WHERE NOT (start)-[:RELATES_TO]-(distant)
        WITH bridge, collect(DISTINCT distant.name) AS connects_to
        WHERE size(connects_to) > 1
        RETURN bridge {.*, connects_to: connects_to} AS bridge_entity
        ORDER BY size(connects_to) DESC
        LIMIT 10
        """
        with self.client.session() as session:
            result = session.run(query, name=entity_name.lower().strip())
            return [record["bridge_entity"] for record in result]
    
    def get_entity_clusters(self) -> list[dict]:
        """
        Identify clusters of related entities.
        Returns groups of entities that are densely connected.
        """
        query = """
        MATCH (e:Entity)-[r:RELATES_TO]-(other:Entity)
        WITH e, collect(DISTINCT other.name) AS connections
        WHERE size(connections) >= 2
        RETURN e.name AS entity, 
               e.type AS type,
               connections,
               size(connections) AS connection_count
        ORDER BY connection_count DESC
        LIMIT 20
        """
        with self.client.session() as session:
            result = session.run(query)
            return [dict(record) for record in result]


def get_graph_traversal() -> GraphTraversal:
    """Factory function for GraphTraversal."""
    return GraphTraversal()
