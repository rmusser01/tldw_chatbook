"""RAG indexing state v1 adds progress receipts per physical vector collection."""

CREATE_PROJECTION_ITEMS = """CREATE TABLE projection_items (
    collection_id TEXT NOT NULL,
    item_type TEXT NOT NULL,
    item_id TEXT NOT NULL,
    last_modified TEXT NOT NULL,
    metadata TEXT,
    PRIMARY KEY (collection_id, item_type, item_id)
)"""
