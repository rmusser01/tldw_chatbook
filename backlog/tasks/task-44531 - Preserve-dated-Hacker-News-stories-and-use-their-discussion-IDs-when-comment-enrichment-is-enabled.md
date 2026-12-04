---
id: TASK-44531
title: Preserve dated Hacker News stories and use their discussion IDs when comment
  enrichment is enabled
status: Done
created_date: 2026-12-02 18:23
priority: low
references:
- tldw_chatbook/Subscriptions/scrapers/hackernews_scraper.py
- tldw_chatbook/Subscriptions/scrapers/__init__.py
- tldw_chatbook/Subscriptions/web_scraping_pipelines.py
updated_date: 2026-12-02 19:23
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding LX-04 on b2ecb269f0b01355e40ff65c99afedf8fa561491.

Enable include_comments for a front-page RSS story with a publication date, an external article URL and an HN <comments> link. The exposed HN scraper returns no story because it raises during enrichment, and it never requests comments for ordinary externally linked articles.

Reached through Optional Python scraping extension: ScrapingPipelineFactory.create_pipeline(config for registered 'hn') → BaseScrapingPipeline.scrape → HackerNewsScrapingPipeline.fetch_content. No shell Watchlists constructor uses this factory at the audit base.. Affected code is HackerNewsScrapingPipeline._fetch_with_comments.

Evidence (measured). library_component_probes.py supplied a dated fixed RSS document with an external article URL and a discussion link ending in id=42. Plain parsing returned one item with hn_id=42; scrape with include_comments raised TypeError: Object of type datetime is not JSON serializable. The monitored HTTP boundary saw zero comment requests. The enriched path derives the ID from item.url rather than the parsed discussion metadata and serializes item.__dict__.

Smallest improvement. Carry the parsed discussion ID into enrichment and return items through a serialization/parsing contract that preserves publication time, story fields and comments.

Related work. Searched active, completed and archived Backlog by scraper filename, HackerNewsScrapingPipeline, include_comments plus serialization, comments and RSS. TASK-19733 addressed HTTP redirect header handling, a separate issue. The original module audit mapped no matching finding.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A registered HN pipeline scraping a dated offline RSS fixture in comment mode yields the original title, URL and date.
- [x] #2 For an external story link whose discussion URL contains id=42, the pipeline retrieves story 42 exactly once, retains its comments, and preserves the story when comment lookup fails.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: N/A. Preserve RSS stories and dates through the existing pipeline, fetch comments by conventionally parsed discussion ID, and test registered-pipeline success and per-story failure.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Use the parsed discussion ID for optional comment retrieval. Enriched RSS stories preserve all parsed fields and reconstruct their timezone-aware publication dates. A failed comment request leaves the original story available. Both registered-pipeline tests passed with recorded HTTP success and failure, and changed files pass Ruff.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
