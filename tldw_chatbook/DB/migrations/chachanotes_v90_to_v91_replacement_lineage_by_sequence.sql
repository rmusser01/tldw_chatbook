-- ChaChaNotes v90 -> v91: decide replacement lineage from stored sequences
-- (TASK-42130).
--
-- console_trace_surface_replacements_lineage asks three questions of every
-- replacement row: is node X on node Y's predecessor chain? Since v56 it
-- answered each by walking that chain node by node toward the segment root,
-- so one row cost time in proportion to the segment's stored depth, and a
-- chained replacement (ADR-337 amendment 2026-11-06) of up to 257 rows held
-- the write lock for about 38 s at the 256-link cap.
--
-- The schema already fixes the shape of every chain, so the walk is not
-- needed:
--   * a segment holds at most one node per sequence (UNIQUE(segment_id,
--     sequence));
--   * a node's predecessor is the node at sequence - 1 in its own segment, or
--     the segment's inherited head; only a root-less segment's sequence 0 has
--     none (console_trace_surface_nodes_contiguous, at insert);
--   * nodes and segments never change (the *_no_update triggers), and only
--     trace GC deletes them, re-checking the foreign keys of every child
--     table before it commits;
--   * every predecessor and inherited-head reference resolves (foreign keys,
--     on for every ChaChaNotes connection).
-- So a node's chain is exactly its own segment's nodes at or below its
-- sequence, then its segment's inherited head's chain. X is on Y's chain
-- exactly when, for some segment in Y's lineage, X is that segment's node at
-- or below the sequence the lineage reaches it through. This is the lineage
-- ConsoleTraceRepository.read_lineage_surface_nodes already reads by.
--
-- The rewritten trigger makes the same nine checks with that test, so each
-- costs one step per segment in the lineage (the fork depth), not one per
-- node. Each lineage step must reach a lower sequence, which every chain the
-- schema admits does, so the recursion ends even on a damaged file.
-- Tests/DB/test_console_trace_replacement_lineage_refusals.py pins every
-- refusal on both versions, and
-- Tests/DB/test_chachanotes_v90_replacement_lineage_trigger.py compares the
-- two triggers' decisions on every candidate row of a forked graph.
--
-- The owner guard is recreated unchanged afterwards, so it still fires
-- first, as it has since v87: a row both triggers refuse keeps its message.

DROP TRIGGER console_trace_surface_replacements_lineage;
CREATE TRIGGER console_trace_surface_replacements_lineage
BEFORE INSERT ON console_trace_surface_replacements
WHEN NOT EXISTS (
  WITH RECURSIVE
  inherited_lineage(segment_id, through_sequence) AS (
    SELECT node.segment_id, node.sequence
      FROM console_trace_segments AS segment
      JOIN console_trace_surface_nodes AS node
        ON node.node_id = segment.inherited_surface_head_id
     WHERE segment.segment_id = NEW.segment_id
    UNION ALL
    SELECT head.segment_id, head.sequence
      FROM inherited_lineage AS level
      JOIN console_trace_segments AS segment
        ON segment.segment_id = level.segment_id
      JOIN console_trace_surface_nodes AS head
        ON head.node_id = segment.inherited_surface_head_id
     WHERE head.sequence < level.through_sequence
  ),
  predecessor_lineage(segment_id, through_sequence) AS (
    SELECT node.segment_id, node.sequence
      FROM console_trace_surface_nodes AS node
     WHERE node.node_id = NEW.predecessor_head_id
    UNION ALL
    SELECT head.segment_id, head.sequence
      FROM predecessor_lineage AS level
      JOIN console_trace_segments AS segment
        ON segment.segment_id = level.segment_id
      JOIN console_trace_surface_nodes AS head
        ON head.node_id = segment.inherited_surface_head_id
     WHERE head.sequence < level.through_sequence
  ),
  replacement_lineage(segment_id, through_sequence) AS (
    SELECT node.segment_id, node.sequence
      FROM console_trace_surface_nodes AS node
     WHERE node.node_id = NEW.replacement_node_id
    UNION ALL
    SELECT head.segment_id, head.sequence
      FROM replacement_lineage AS level
      JOIN console_trace_segments AS segment
        ON segment.segment_id = level.segment_id
      JOIN console_trace_surface_nodes AS head
        ON head.node_id = segment.inherited_surface_head_id
     WHERE head.sequence < level.through_sequence
  )
  SELECT 1
    FROM console_trace_segments AS segment
    JOIN console_trace_surface_nodes AS predecessor_head
      ON predecessor_head.node_id = NEW.predecessor_head_id
    JOIN console_trace_surface_nodes AS replacement
      ON replacement.node_id = NEW.replacement_node_id
    JOIN console_trace_surface_nodes AS range_start
      ON range_start.node_id = NEW.start_node_id
    JOIN console_trace_surface_nodes AS range_end
      ON range_end.node_id = NEW.end_node_id
   WHERE segment.segment_id = NEW.segment_id
     AND (
       (segment.parent_segment_id IS NULL AND
        predecessor_head.segment_id = NEW.segment_id) OR
       (segment.parent_segment_id IS NOT NULL AND (
         (predecessor_head.segment_id = NEW.segment_id AND EXISTS (
           SELECT 1
             FROM predecessor_lineage AS level
             JOIN console_trace_surface_nodes AS inherited_head
               ON inherited_head.node_id = segment.inherited_surface_head_id
            WHERE level.segment_id = inherited_head.segment_id
              AND level.through_sequence >= inherited_head.sequence
         )) OR
         EXISTS (
           SELECT 1 FROM inherited_lineage AS level
            WHERE level.segment_id = predecessor_head.segment_id
              AND level.through_sequence >= predecessor_head.sequence
         )
       ))
     )
     AND replacement.segment_id = NEW.segment_id
     AND replacement.node_id <> predecessor_head.node_id
     AND EXISTS (
       SELECT 1 FROM predecessor_lineage AS level
        WHERE level.segment_id = range_start.segment_id
          AND level.through_sequence >= range_start.sequence
     )
     AND EXISTS (
       SELECT 1 FROM predecessor_lineage AS level
        WHERE level.segment_id = range_end.segment_id
          AND level.through_sequence >= range_end.sequence
     )
     AND EXISTS (
       SELECT 1 FROM replacement_lineage AS level
        WHERE level.segment_id = predecessor_head.segment_id
          AND level.through_sequence >= predecessor_head.sequence
     )
)
BEGIN
  SELECT RAISE(ABORT, 'surface replacement references must remain within lineage');
END;

DROP TRIGGER console_trace_surface_replacements_owner_guard;
CREATE TRIGGER console_trace_surface_replacements_owner_guard
BEFORE INSERT ON console_trace_surface_replacements
WHEN NOT EXISTS (
  WITH RECURSIVE segment_ancestry(segment_id, depth) AS (
    SELECT COALESCE((
      SELECT owner.root_segment_id
        FROM console_trace_child_segments AS link
        JOIN console_trace_owners AS owner
          ON owner.owner_id = link.owner_id
       WHERE link.segment_id = NEW.segment_id
    ), NEW.segment_id), 0
    UNION ALL
    SELECT segment.parent_segment_id, child.depth + 1
      FROM console_trace_segments AS segment
      JOIN segment_ancestry AS child
        ON child.segment_id = segment.segment_id
     WHERE segment.parent_segment_id IS NOT NULL
  ),
  effective_owner AS (
    SELECT owner.attached
      FROM segment_ancestry AS owned
      JOIN console_trace_owners AS owner
        ON owner.root_segment_id = owned.segment_id
     ORDER BY owned.depth
     LIMIT 1
  )
  SELECT 1 FROM effective_owner WHERE attached = 1
)
BEGIN
  SELECT RAISE(
    ABORT,
    'surface replacement requires one active effective owner'
  );
END;
