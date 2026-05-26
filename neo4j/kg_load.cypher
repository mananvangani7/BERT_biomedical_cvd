// ============================================================================
// kg_load.cypher
// CVD Phase 1 — Neo4j Knowledge Graph Load Script
// ============================================================================
// Run AFTER build_kg_tables.py has produced the CSV tables.
// Copy the kg_tables/ folder to your local machine, then update the
// file:/// paths below to point to where you placed the CSVs.
//
// LOAD ORDER (respect this — relationships require nodes to exist):
//   1. Constraints + indexes
//   2. Paper nodes
//   3. Entity nodes (Chemical, Disease, Gene, Organism, NegatedEntity)
//   4. Relationships
//
// Neo4j version: 5.x (LOAD CSV syntax)
// Batch size: 1000 (adjust if memory constrained)
//
// USAGE:
//   neo4j-shell -file kg_load.cypher
//   OR paste sections into Neo4j Browser
// ============================================================================

// ── 1. CONSTRAINTS AND INDEXES ──────────────────────────────────────────────
// Run once. Idempotent — safe to re-run.

CREATE CONSTRAINT paper_pmid IF NOT EXISTS
  FOR (p:Paper) REQUIRE p.pmid IS UNIQUE;

CREATE CONSTRAINT chemical_node_id IF NOT EXISTS
  FOR (c:Chemical) REQUIRE c.node_id IS UNIQUE;

CREATE CONSTRAINT disease_node_id IF NOT EXISTS
  FOR (d:Disease) REQUIRE d.node_id IS UNIQUE;

CREATE CONSTRAINT gene_node_id IF NOT EXISTS
  FOR (g:Gene) REQUIRE g.node_id IS UNIQUE;

CREATE CONSTRAINT organism_node_id IF NOT EXISTS
  FOR (o:Organism) REQUIRE o.node_id IS UNIQUE;

CREATE CONSTRAINT negated_node_id IF NOT EXISTS
  FOR (n:NegatedEntity) REQUIRE n.node_id IS UNIQUE;

// Full-text index for entity name search
CREATE FULLTEXT INDEX entity_name_fts IF NOT EXISTS
  FOR (n:Chemical|Disease|Gene|Organism)
  ON EACH [n.word, n.canonical_name];

// Index on CUI for fast lookup
CREATE INDEX chemical_cui IF NOT EXISTS FOR (c:Chemical) ON (c.cui);
CREATE INDEX disease_cui  IF NOT EXISTS FOR (d:Disease)  ON (d.cui);
CREATE INDEX gene_cui     IF NOT EXISTS FOR (g:Gene)     ON (g.cui);
CREATE INDEX organism_cui IF NOT EXISTS FOR (o:Organism) ON (o.cui);
CREATE INDEX paper_year   IF NOT EXISTS FOR (p:Paper)    ON (p.year);
CREATE INDEX paper_journal IF NOT EXISTS FOR (p:Paper)   ON (p.journal);


// ── 2. PAPER NODES ──────────────────────────────────────────────────────────
// Update the file path to match your local kg_tables/ directory

:auto LOAD CSV WITH HEADERS FROM 'file:///kg_tables/nodes_paper.csv' AS row
CALL {
  WITH row
  MERGE (p:Paper {pmid: row.pmid})
  SET
    p.title               = row.title,
    p.year                = toInteger(row.year),
    p.journal             = row.journal,
    p.journal_abbreviation = row.journal_abbreviation,
    p.issn                = row.issn,
    p.doi                 = row.doi,
    p.pages               = row.pages,
    p.matched_term        = row.matched_term
} IN TRANSACTIONS OF 1000 ROWS;


// ── 3a. CHEMICAL NODES ──────────────────────────────────────────────────────

:auto LOAD CSV WITH HEADERS FROM 'file:///kg_tables/nodes_chemical.csv' AS row
CALL {
  WITH row
  MERGE (c:Chemical {node_id: row.node_id})
  SET
    c.word           = row.word,
    c.norm_word      = row.norm_word,
    c.cui            = row.cui,
    c.canonical_name = row.canonical_name,
    c.cui_resolved   = (row.cui_resolved = 'true'),
    c.entity_type    = row.entity_type
} IN TRANSACTIONS OF 1000 ROWS;


// ── 3b. DISEASE NODES ──────────────────────────────────────────────────────

:auto LOAD CSV WITH HEADERS FROM 'file:///kg_tables/nodes_disease.csv' AS row
CALL {
  WITH row
  MERGE (d:Disease {node_id: row.node_id})
  SET
    d.word           = row.word,
    d.norm_word      = row.norm_word,
    d.cui            = row.cui,
    d.canonical_name = row.canonical_name,
    d.cui_resolved   = (row.cui_resolved = 'true'),
    d.entity_type    = row.entity_type
} IN TRANSACTIONS OF 1000 ROWS;


// ── 3c. GENE NODES ──────────────────────────────────────────────────────────

:auto LOAD CSV WITH HEADERS FROM 'file:///kg_tables/nodes_gene.csv' AS row
CALL {
  WITH row
  MERGE (g:Gene {node_id: row.node_id})
  SET
    g.word           = row.word,
    g.norm_word      = row.norm_word,
    g.cui            = row.cui,
    g.canonical_name = row.canonical_name,
    g.cui_resolved   = (row.cui_resolved = 'true'),
    g.entity_type    = row.entity_type
} IN TRANSACTIONS OF 1000 ROWS;


// ── 3d. ORGANISM NODES ──────────────────────────────────────────────────────

:auto LOAD CSV WITH HEADERS FROM 'file:///kg_tables/nodes_organism.csv' AS row
CALL {
  WITH row
  MERGE (o:Organism {node_id: row.node_id})
  SET
    o.word           = row.word,
    o.norm_word      = row.norm_word,
    o.cui            = row.cui,
    o.canonical_name = row.canonical_name,
    o.cui_resolved   = (row.cui_resolved = 'true'),
    o.entity_type    = row.entity_type
} IN TRANSACTIONS OF 1000 ROWS;


// ── 3e. NEGATED ENTITY NODES ────────────────────────────────────────────────

:auto LOAD CSV WITH HEADERS FROM 'file:///kg_tables/nodes_negated.csv' AS row
CALL {
  WITH row
  MERGE (n:NegatedEntity {node_id: row.node_id})
  SET
    n.norm_word   = row.norm_word,
    n.entity_type = row.entity_type
} IN TRANSACTIONS OF 1000 ROWS;


// ── 4a. PAPER → CHEMICAL RELATIONSHIPS ──────────────────────────────────────

:auto LOAD CSV WITH HEADERS FROM 'file:///kg_tables/rels_paper_chemical.csv' AS row
CALL {
  WITH row
  MATCH (p:Paper    {pmid:    row.pmid})
  MATCH (c:Chemical {node_id: row.node_id})
  MERGE (p)-[r:MENTIONS_CHEMICAL {pmid: row.pmid, node_id: row.node_id}]->(c)
  SET
    r.word        = row.word,
    r.confidence  = toFloat(row.confidence),
    r.vote_count  = toInteger(row.vote_count),
    r.negated     = (row.negated = 'true')
} IN TRANSACTIONS OF 1000 ROWS;


// ── 4b. PAPER → DISEASE RELATIONSHIPS ───────────────────────────────────────

:auto LOAD CSV WITH HEADERS FROM 'file:///kg_tables/rels_paper_disease.csv' AS row
CALL {
  WITH row
  MATCH (p:Paper   {pmid:    row.pmid})
  MATCH (d:Disease {node_id: row.node_id})
  MERGE (p)-[r:MENTIONS_DISEASE {pmid: row.pmid, node_id: row.node_id}]->(d)
  SET
    r.word        = row.word,
    r.confidence  = toFloat(row.confidence),
    r.vote_count  = toInteger(row.vote_count),
    r.negated     = (row.negated = 'true')
} IN TRANSACTIONS OF 1000 ROWS;


// ── 4c. PAPER → GENE RELATIONSHIPS ──────────────────────────────────────────

:auto LOAD CSV WITH HEADERS FROM 'file:///kg_tables/rels_paper_gene.csv' AS row
CALL {
  WITH row
  MATCH (p:Paper {pmid:    row.pmid})
  MATCH (g:Gene  {node_id: row.node_id})
  MERGE (p)-[r:MENTIONS_GENE {pmid: row.pmid, node_id: row.node_id}]->(g)
  SET
    r.word        = row.word,
    r.confidence  = toFloat(row.confidence),
    r.vote_count  = toInteger(row.vote_count),
    r.negated     = (row.negated = 'true')
} IN TRANSACTIONS OF 1000 ROWS;


// ── 4d. PAPER → ORGANISM RELATIONSHIPS ──────────────────────────────────────

:auto LOAD CSV WITH HEADERS FROM 'file:///kg_tables/rels_paper_organism.csv' AS row
CALL {
  WITH row
  MATCH (p:Paper    {pmid:    row.pmid})
  MATCH (o:Organism {node_id: row.node_id})
  MERGE (p)-[r:MENTIONS_ORGANISM {pmid: row.pmid, node_id: row.node_id}]->(o)
  SET
    r.word        = row.word,
    r.confidence  = toFloat(row.confidence),
    r.vote_count  = toInteger(row.vote_count),
    r.negated     = (row.negated = 'true')
} IN TRANSACTIONS OF 1000 ROWS;


// ── 4e. PAPER → NEGATED ENTITY RELATIONSHIPS ────────────────────────────────

:auto LOAD CSV WITH HEADERS FROM 'file:///kg_tables/rels_paper_negated.csv' AS row
CALL {
  WITH row
  MATCH (p:Paper         {pmid:    row.pmid})
  MATCH (n:NegatedEntity {node_id: row.node_id})
  MERGE (p)-[r:HAS_NEGATED_MENTION {pmid: row.pmid, node_id: row.node_id}]->(n)
  SET
    r.word            = row.word,
    r.entity_type     = row.entity_type,
    r.cui             = row.cui,
    r.canonical_name  = row.canonical_name
} IN TRANSACTIONS OF 1000 ROWS;


// ── 5. VERIFICATION QUERIES ──────────────────────────────────────────────────
// Run these after loading to verify node and relationship counts.

MATCH (p:Paper)          RETURN 'Paper'          AS label, count(p) AS n;
MATCH (c:Chemical)       RETURN 'Chemical'       AS label, count(c) AS n;
MATCH (d:Disease)        RETURN 'Disease'        AS label, count(d) AS n;
MATCH (g:Gene)           RETURN 'Gene'           AS label, count(g) AS n;
MATCH (o:Organism)       RETURN 'Organism'       AS label, count(o) AS n;
MATCH (n:NegatedEntity)  RETURN 'NegatedEntity'  AS label, count(n) AS n;

MATCH ()-[r:MENTIONS_CHEMICAL]->()    RETURN 'MENTIONS_CHEMICAL'    AS rel, count(r) AS n;
MATCH ()-[r:MENTIONS_DISEASE]->()     RETURN 'MENTIONS_DISEASE'     AS rel, count(r) AS n;
MATCH ()-[r:MENTIONS_GENE]->()        RETURN 'MENTIONS_GENE'        AS rel, count(r) AS n;
MATCH ()-[r:MENTIONS_ORGANISM]->()    RETURN 'MENTIONS_ORGANISM'    AS rel, count(r) AS n;
MATCH ()-[r:HAS_NEGATED_MENTION]->()  RETURN 'HAS_NEGATED_MENTION'  AS rel, count(r) AS n;


// ── 6. EXAMPLE QUERIES ──────────────────────────────────────────────────────
// Uncomment to explore the graph after loading.

// Q1: Papers mentioning simvastatin (by canonical name)
// MATCH (p:Paper)-[:MENTIONS_CHEMICAL]->(c:Chemical)
// WHERE toLower(c.canonical_name) CONTAINS 'simvastatin'
// RETURN p.pmid, p.title, p.year, c.word, c.cui
// LIMIT 10;

// Q2: Most mentioned chemicals across corpus
// MATCH (p:Paper)-[r:MENTIONS_CHEMICAL]->(c:Chemical)
// RETURN c.canonical_name, c.cui, count(r) AS mention_count
// ORDER BY mention_count DESC LIMIT 20;

// Q3: Papers with both a specific drug and a specific disease
// MATCH (p:Paper)-[:MENTIONS_CHEMICAL]->(c:Chemical),
//       (p)-[:MENTIONS_DISEASE]->(d:Disease)
// WHERE c.cui = 'C0037492'    // simvastatin
//   AND d.cui = 'C0010054'    // coronary artery disease
// RETURN p.pmid, p.year, p.journal LIMIT 20;

// Q4: Negated chemicals — what is mentioned but explicitly negated
// MATCH (p:Paper)-[:HAS_NEGATED_MENTION]->(n:NegatedEntity)
// WHERE n.entity_type = 'chemical'
// RETURN n.norm_word, count(p) AS papers_with_negation
// ORDER BY papers_with_negation DESC LIMIT 20;

// Q5: Chemical-Disease co-mention network (most connected entities)
// MATCH (c:Chemical)<-[:MENTIONS_CHEMICAL]-(p:Paper)-[:MENTIONS_DISEASE]->(d:Disease)
// RETURN c.canonical_name, d.canonical_name, count(p) AS co_mentions
// ORDER BY co_mentions DESC LIMIT 30;

// Q6: Papers from a specific journal by year
// MATCH (p:Paper) WHERE p.journal CONTAINS 'Circulation'
// RETURN p.year, count(p) AS n ORDER BY p.year;

// Q7: Gene-disease co-mentions (potential causal relationships)
// MATCH (g:Gene)<-[:MENTIONS_GENE]-(p:Paper)-[:MENTIONS_DISEASE]->(d:Disease)
// WHERE NOT (p)-[:HAS_NEGATED_MENTION]->(:NegatedEntity {entity_type:'gene'})
// RETURN g.canonical_name, d.canonical_name, count(p) AS co_mentions
// ORDER BY co_mentions DESC LIMIT 20;
