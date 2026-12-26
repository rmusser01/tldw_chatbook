# Book_Ingestion_Lib.py
#########################################
# Library to hold functions for ingesting and processing book files.
# This library provides capabilities for:
# - Extracting metadata and content from EPUB, HTML, XML, OPML, and plain text files.
# - Converting EPUB files to Markdown.
# - Chunking text content using various strategies.
# - Performing summarization/analysis on content or chunks (via external LLM calls).
# - Processing ZIP archives containing EPUB files.
# - Ingesting text files into a database (specific functions).
#
# Note: While many processing functions are designed to be database-agnostic,
# some older functions (`ingest_text_file`, `ingest_folder`) directly interact
# with a database.
####################
# Function List (Generated documentation covers all functions below)
#
# 1. extract_epub_metadata_from_text
# 2. format_toc_item
# 3. slugify
# 4. epub_to_markdown
# 5. extract_epub_metadata_from_epub_obj
# 6. read_epub_filtered
# 7. read_epub
# 8. xml_to_markdown
# 9. opml_to_markdown
# 10. process_epub
# 11. process_zip_of_epubs
# 12. _process_markup_or_plain_text
# 13. extract_epub_metadata
# 14. ingest_text_file
# 15. ingest_folder
#
####################
#
# Imports
import os
import posixpath
import re
import stat
import tempfile
import threading
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple, Union, TYPE_CHECKING
from urllib.parse import unquote, urlsplit

#
# External Imports
# Handle optional ebook processing dependencies
try:
    import defusedxml.ElementTree as ET

    DEFUSEDXML_AVAILABLE = True
except ImportError:
    DEFUSEDXML_AVAILABLE = False
    import xml.etree.ElementTree as ET  # Fallback to standard library

try:
    from bs4 import BeautifulSoup

    BS4_AVAILABLE = True
except ImportError:
    BS4_AVAILABLE = False
    BeautifulSoup = None

try:
    import ebooklib
    from ebooklib import epub

    EBOOKLIB_AVAILABLE = True
except ImportError:
    EBOOKLIB_AVAILABLE = False
    ebooklib = None
    epub = None

# For type checking only
if TYPE_CHECKING:
    if EBOOKLIB_AVAILABLE:
        from ebooklib import epub
    else:
        # Create a dummy type for type hints when ebooklib is not available
        class epub:
            EpubBook = Any


try:
    import html2text

    HTML2TEXT_AVAILABLE = True
except ImportError:
    HTML2TEXT_AVAILABLE = False
    html2text = None

# Check if core ebook dependencies are available
EBOOK_PROCESSING_AVAILABLE = EBOOKLIB_AVAILABLE and DEFUSEDXML_AVAILABLE

#
# Import Local
# NOTE: `analyze` (LLM_Calls.Summarization_General_Lib) is intentionally NOT
# imported at module level -- it pulls in nltk (via Chunk_Lib) and should
# only load when LLM analysis is actually invoked, not just from parsing an
# ebook. See the analysis call sites below for the deferred imports.
# Moved chunking imports to be lazy to avoid circular dependency
from ..Metrics.metrics_logger import log_counter, log_histogram  # noqa: E402
from loguru import logger  # noqa: E402
from ..Utils.optional_deps import get_safe_import  # noqa: E402
from ..Utils.path_validation import validate_path_simple  # noqa: E402
#
#######################################################################################################################
# Function Definitions
#

_MAX_EPUB_ARCHIVE_MEMBERS = 10_000
_MAX_EPUB_MEMBER_BYTES = 64 * 1024 * 1024
_MAX_EPUB_MARKUP_BYTES = 16 * 1024 * 1024
_MAX_EPUB_TOTAL_BYTES = 128 * 1024 * 1024
_MAX_EPUB_COMPRESSION_RATIO = 200
_MAX_ZIP_EPUB_MEMBERS = 1000
_MAX_ZIP_EPUB_MEMBER_BYTES = 128 * 1024 * 1024
_MAX_ZIP_EPUB_TOTAL_BYTES = 512 * 1024 * 1024
_EPUB_ARCHIVE_LIMIT_ERROR = "EPUB archive exceeds safety limits."


def _safe_extract_epubs_from_zip(
    zip_ref: zipfile.ZipFile, dest_dir: Path
) -> list[Path]:
    """Extract only safe, bounded ``.epub`` members from a ZIP archive."""
    dest_root = dest_dir.resolve()
    members = zip_ref.infolist()
    if len(members) > _MAX_ZIP_EPUB_MEMBERS:
        raise ValueError(
            f"ZIP archive contains too many entries ({len(members)} > {_MAX_ZIP_EPUB_MEMBERS})."
        )
    extracted: list[Path] = []
    total_written = 0
    for info in members:
        mode = (info.external_attr >> 16) & 0xFFFF
        if stat.S_ISLNK(mode):
            raise ValueError(f"ZIP archive contains disallowed symlink entry: {info.filename!r}")
        raw_name = info.filename
        if "\x00" in raw_name or raw_name.startswith(("/", "\\")):
            raise ValueError(f"ZIP archive contains unsafe member path: {raw_name!r}")
        normalized = posixpath.normpath(raw_name.replace("\\", "/"))
        if (
            normalized in {"", ".", ".."}
            or normalized.startswith("../")
            or ":" in normalized.split("/", 1)[0]
        ):
            raise ValueError(f"ZIP archive contains path traversal entry: {raw_name!r}")
        if info.is_dir():
            continue
        target_path = (dest_root / normalized).resolve()
        if not target_path.is_relative_to(dest_root):
            raise ValueError(f"ZIP archive member escapes destination: {raw_name!r}")
        if target_path.suffix.lower() != ".epub":
            continue
        if info.file_size > _MAX_ZIP_EPUB_MEMBER_BYTES:
            raise ValueError(
                f"EPUB entry {raw_name!r} exceeds per-file limit ({_MAX_ZIP_EPUB_MEMBER_BYTES} bytes)."
            )
        target_path.parent.mkdir(parents=True, exist_ok=True)
        member_written = 0
        with zip_ref.open(info, "r") as src, open(target_path, "wb") as dst:
            while True:
                chunk = src.read(65536)
                if not chunk:
                    break
                member_written += len(chunk)
                total_written += len(chunk)
                if member_written > _MAX_ZIP_EPUB_MEMBER_BYTES:
                    raise ValueError(
                        f"EPUB entry {raw_name!r} exceeds per-file limit ({_MAX_ZIP_EPUB_MEMBER_BYTES} bytes)."
                    )
                if total_written > _MAX_ZIP_EPUB_TOTAL_BYTES:
                    raise ValueError(
                        f"ZIP archive exceeds total extracted size limit ({_MAX_ZIP_EPUB_TOTAL_BYTES} bytes)."
                    )
                dst.write(chunk)
        extracted.append(target_path)
    return extracted
_EPUB_MARKUP_SUFFIXES = frozenset({".htm", ".html", ".ncx", ".opf", ".xhtml", ".xml"})


def _normalize_epub_member_name(name: str) -> Optional[str]:
    """Return a comparable, archive-root-relative EPUB member name."""
    decoded = unquote(urlsplit(name).path).replace("\\", "/")
    normalized = posixpath.normpath(decoded).lstrip("/")
    if normalized in {"", ".", ".."} or normalized.startswith("../"):
        return None
    return normalized


def _xml_local_name(tag: object) -> str:
    return str(tag).rsplit("}", 1)[-1]


def _manifest_declared_markup_members(
    archive: zipfile.ZipFile,
    members_by_name: Dict[str, zipfile.ZipInfo],
) -> set[str]:
    """Find package/document members whose media type declares markup."""
    container_info = members_by_name.get("META-INF/container.xml")
    if container_info is None:
        return set()
    container_root = ET.fromstring(archive.read(container_info))
    rootfile_path = next(
        (
            element.attrib.get("full-path", "")
            for element in container_root.iter()
            if _xml_local_name(element.tag) == "rootfile"
            and element.attrib.get("full-path")
        ),
        "",
    )
    normalized_rootfile = _normalize_epub_member_name(rootfile_path)
    if normalized_rootfile is None:
        raise ValueError(_EPUB_ARCHIVE_LIMIT_ERROR)
    package_info = members_by_name.get(normalized_rootfile)
    if package_info is None:
        raise ValueError(_EPUB_ARCHIVE_LIMIT_ERROR)
    if package_info.file_size > _MAX_EPUB_MARKUP_BYTES:
        raise ValueError(_EPUB_ARCHIVE_LIMIT_ERROR)

    package_root = ET.fromstring(archive.read(package_info))
    package_directory = posixpath.dirname(normalized_rootfile)
    declared = {normalized_rootfile}
    for element in package_root.iter():
        if _xml_local_name(element.tag) != "item":
            continue
        media_type = element.attrib.get("media-type", "").strip().lower()
        if not (
            media_type in {"text/html", "application/xml", "text/xml"}
            or media_type.endswith("+xml")
        ):
            continue
        href = unquote(urlsplit(element.attrib.get("href", "")).path).replace("\\", "/")
        if not href:
            raise ValueError(_EPUB_ARCHIVE_LIMIT_ERROR)
        resolved = _normalize_epub_member_name(posixpath.join(package_directory, href))
        if resolved is None or resolved not in members_by_name:
            raise ValueError(_EPUB_ARCHIVE_LIMIT_ERROR)
        declared.add(resolved)
    return declared


def _validate_epub_archive(file_path: Union[str, Path]) -> Path:
    """Validate an EPUB path and reject ZIP shapes that can exhaust memory."""
    validated_path = validate_path_simple(file_path, require_exists=True)
    try:
        with zipfile.ZipFile(validated_path) as archive:
            members = archive.infolist()
            if len(members) > _MAX_EPUB_ARCHIVE_MEMBERS:
                raise ValueError(_EPUB_ARCHIVE_LIMIT_ERROR)

            total_bytes = 0
            markup_bytes = 0
            suffix_markup_names: set[str] = set()
            for member in members:
                if (
                    member.file_size < 0
                    or member.compress_size < 0
                    or member.file_size > _MAX_EPUB_MEMBER_BYTES
                    or member.file_size
                    > max(member.compress_size, 1) * _MAX_EPUB_COMPRESSION_RATIO
                ):
                    raise ValueError(_EPUB_ARCHIVE_LIMIT_ERROR)
                total_bytes += member.file_size
                if total_bytes > _MAX_EPUB_TOTAL_BYTES:
                    raise ValueError(_EPUB_ARCHIVE_LIMIT_ERROR)
                if Path(member.filename).suffix.lower() in _EPUB_MARKUP_SUFFIXES:
                    markup_bytes += member.file_size
                    normalized = _normalize_epub_member_name(member.filename)
                    if normalized is not None:
                        suffix_markup_names.add(normalized)
                    if markup_bytes > _MAX_EPUB_MARKUP_BYTES:
                        raise ValueError(_EPUB_ARCHIVE_LIMIT_ERROR)

            members_by_name = {
                normalized: member
                for member in members
                if (normalized := _normalize_epub_member_name(member.filename))
                is not None
            }
            try:
                declared_markup = _manifest_declared_markup_members(
                    archive,
                    members_by_name,
                )
            except Exception as exc:
                if _is_epub_archive_limit_error(exc):
                    raise
                # Parser disagreement must not turn manifest classification
                # into a fail-open path for custom-extension document content.
                raise ValueError(_EPUB_ARCHIVE_LIMIT_ERROR) from exc

            for member_name in declared_markup - suffix_markup_names:
                markup_bytes += members_by_name[member_name].file_size
                if markup_bytes > _MAX_EPUB_MARKUP_BYTES:
                    raise ValueError(_EPUB_ARCHIVE_LIMIT_ERROR)
    except (OSError, zipfile.BadZipFile):
        pass  # Preserve the existing ebooklib format/error handling.
    return validated_path


def _read_epub_checked(file_path: Union[str, Path]) -> "epub.EpubBook":
    """Open an EPUB through the single archive-admission choke point."""
    validated_path = _validate_epub_archive(file_path)
    return epub.read_epub(str(validated_path))


def _is_epub_archive_limit_error(exc: BaseException) -> bool:
    return isinstance(exc, ValueError) and str(exc) == _EPUB_ARCHIVE_LIMIT_ERROR


def process_ebook(
    file_path: str,
    title_override: Optional[str] = None,
    author_override: Optional[str] = None,
    keywords: Optional[List[str]] = None,
    custom_prompt: Optional[str] = None,
    system_prompt: Optional[str] = None,
    perform_chunking: bool = True,
    chunk_options: Optional[Dict[str, Any]] = None,
    perform_analysis: bool = False,
    api_name: Optional[str] = None,
    api_key: Optional[str] = None,
    keyless_ok: bool = False,
    summarize_recursively: bool = False,
    extraction_method: str = "filtered",
    method: Optional[str] = None,  # Per-type option alias for ``extraction_method``.
    split_chapters: bool = True,  # Per-type option (not yet implemented).
    include_toc: bool = True,  # Per-type option for EPUB TOC extraction.
) -> Dict[str, Any]:
    """
    Process any supported ebook format by routing to the appropriate handler.

    Supported formats: EPUB, MOBI, AZW, AZW3, FB2

    Args:
        Same as process_epub, plus:
        method (str, optional): Alias for ``extraction_method``. ``method``
            takes precedence if provided.
        split_chapters (bool): Reserved for future chapter-level splitting.
            Not yet implemented; passing ``False`` records a warning.
        include_toc (bool): For EPUB files, include the table of contents in
            the extracted text. Defaults to ``True``.

    Returns:
        Same as process_epub
    """
    if not EBOOK_PROCESSING_AVAILABLE:
        raise ImportError(
            "E-book processing libraries not available. Install with: pip install tldw_chatbook[ebook]"
        )

    # Resolve per-type option aliases, preserving backward compatibility for
    # the legacy ``extraction_method`` parameter name.
    extraction_method = method if method is not None else extraction_method

    file_path_obj = Path(file_path)
    file_extension = file_path_obj.suffix.lower()

    logger.info(f"Processing ebook file: {file_path} (format: {file_extension})")

    # Track not-yet-implemented per-type options. ``include_toc`` only applies
    # to EPUB; MOBI/FB2 handlers ignore it gracefully.
    unsupported_options: List[str] = []
    if not split_chapters:
        unsupported_options.append("split_chapters=False")

    # Route to appropriate handler based on file extension
    if file_extension == ".epub":
        return process_epub(
            file_path=file_path,
            title_override=title_override,
            author_override=author_override,
            keywords=keywords,
            custom_prompt=custom_prompt,
            system_prompt=system_prompt,
            perform_chunking=perform_chunking,
            chunk_options=chunk_options,
            perform_analysis=perform_analysis,
            api_name=api_name,
            api_key=api_key,
            keyless_ok=keyless_ok,
            summarize_recursively=summarize_recursively,
            extraction_method=extraction_method,
            include_toc=include_toc,
            unsupported_options=unsupported_options,
        )
    elif file_extension in [".mobi", ".azw", ".azw3"]:
        result = process_mobi(
            file_path=file_path,
            title_override=title_override,
            author_override=author_override,
            keywords=keywords,
            custom_prompt=custom_prompt,
            system_prompt=system_prompt,
            perform_chunking=perform_chunking,
            chunk_options=chunk_options,
            perform_analysis=perform_analysis,
            api_name=api_name,
            api_key=api_key,
            keyless_ok=keyless_ok,
            summarize_recursively=summarize_recursively,
        )
        if unsupported_options:
            result.setdefault("warnings", [])
            if result["warnings"] is None:
                result["warnings"] = []
            result["warnings"].append(
                "Ignored unsupported ebook ingestion option(s): "
                + ", ".join(unsupported_options)
            )
        return result
    elif file_extension == ".fb2":
        result = process_fb2(
            file_path=file_path,
            title_override=title_override,
            author_override=author_override,
            keywords=keywords,
            custom_prompt=custom_prompt,
            system_prompt=system_prompt,
            perform_chunking=perform_chunking,
            chunk_options=chunk_options,
            perform_analysis=perform_analysis,
            api_name=api_name,
            api_key=api_key,
            keyless_ok=keyless_ok,
            summarize_recursively=summarize_recursively,
        )
        if unsupported_options:
            result.setdefault("warnings", [])
            if result["warnings"] is None:
                result["warnings"] = []
            result["warnings"].append(
                "Ignored unsupported ebook ingestion option(s): "
                + ", ".join(unsupported_options)
            )
        return result
    else:
        warnings_list: List[str] = []
        if unsupported_options:
            warnings_list.append(
                "Ignored unsupported ebook ingestion option(s): "
                + ", ".join(unsupported_options)
            )
        return {
            "status": "Error",
            "input_ref": file_path,
            "processing_source": file_path,
            "media_type": "ebook",
            "error": f"Unsupported ebook format: {file_extension}",
            "content": None,
            "metadata": None,
            "chunks": None,
            "analysis": None,
            "keywords": keywords or [],
            "warnings": warnings_list or None,
            "analysis_details": None,
        }


def extract_epub_metadata_from_text(
    content: str,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Extracts Title and Author from a string if specific headers are present.

    Searches for lines starting with "Title:" and "Author:" (case-insensitive)
    and extracts the subsequent text as metadata.

    Args:
        content (str): The text content to search within.

    Returns:
        Tuple[Optional[str], Optional[str]]: A tuple containing the extracted
        title (or None if not found) and author (or None if not found).
    """
    title_match = re.search(r"^Title:\s*(.*?)$", content, re.IGNORECASE | re.MULTILINE)
    author_match = re.search(
        r"^Author:\s*(.*?)$", content, re.IGNORECASE | re.MULTILINE
    )

    title = title_match.group(1).strip() if title_match else None
    author = author_match.group(1).strip() if author_match else None

    return title, author


def format_toc_item(item: Union["epub.Link", "epub.Section", Any], level: int) -> str:
    """
    Formats a table of contents item into Markdown list format.

    It attempts to extract the title from `epub.Link` or `epub.Section` objects.
    For other types, it uses the string representation of the item.

    Args:
        item (Union[epub.Link, epub.Section, Any]): The TOC item, typically
            an `epub.Link` or `epub.Section` object from `ebooklib`.
        level (int): The nesting level for the TOC item, used for indentation
            in the Markdown output (e.g., level 1 for `- item`, level 2 for `  - item`).

    Returns:
        str: A Markdown-formatted string representing the TOC item (e.g., "- [Title](#slug)").
             Returns an empty string if an error occurs during formatting.
    """
    try:
        if isinstance(item, epub.Link):
            title = item.title
        elif isinstance(item, epub.Section):
            title = item.title
        else:
            title = str(item)

        return f"{'  ' * (level - 1)}- [{title}](#{slugify(title)})\n"
    except Exception as e:
        logger.exception(f"Error formatting TOC item: {str(e)}")
        return ""


def slugify(text: str) -> str:
    """
    Converts a string into a slug suitable for Markdown anchors or URLs.

    The process involves:
    1. Replacing sequences of non-alphanumeric characters (excluding underscore,
       which is also replaced) with a single hyphen.
    2. Converting the string to lowercase.
    3. Stripping leading and trailing hyphens.

    Args:
        text (str): The text to slugify.

    Returns:
        str: The slugified text.
    """
    return re.sub(r"[\W_]+", "-", text.lower()).strip("-")


#
# End of Contents modification
############################################################


############################################################
#
# File Conversion Functions


def epub_to_markdown(
    epub_path: str,
    include_toc: bool = True,
) -> Tuple[str, Optional["epub.EpubBook"]]:
    """
    Converts an EPUB file to Markdown format.

    The output includes a generated Table of Contents (TOC) based on the EPUB's
    TOC structure, followed by the content of each document item (chapter)
    in the EPUB. HTML elements like headings, paragraphs, and lists are
    converted to their Markdown equivalents.

    Args:
        epub_path (str): Path to the EPUB file.
        include_toc (bool, optional): If ``True`` (default), prepend the EPUB's
            table of contents to the output.

    Returns:
        Tuple[str, Optional['epub.EpubBook']]: A tuple containing:
            - str: The Markdown-formatted content of the EPUB. If an error occurs
                   during conversion, this string will contain an error message
                   (e.g., "# Error converting EPUB\n\nDetails...").
            - Optional['epub.EpubBook']: The `ebooklib.epub.EpubBook` object if the
                   EPUB was successfully read, otherwise None (e.g., if the file
                   is corrupted or parsing fails).
    """
    if not EBOOKLIB_AVAILABLE:
        raise ImportError(
            "ebooklib not available. Install with: pip install tldw_chatbook[ebook]"
        )

    book = None  # Initialize book
    try:
        logger.info(f"Converting EPUB to Markdown from {epub_path}")
        book = _read_epub_checked(epub_path)
        markdown_content = ""
        if include_toc:
            markdown_content = "# Table of Contents\n\n"

            # Extract and format the table of contents
            toc = book.toc
            for item in toc:
                if isinstance(item, tuple):
                    section, children = item
                    level = 1
                    markdown_content += format_toc_item(section, level)
                    for child in children:
                        markdown_content += format_toc_item(child, level + 1)
                else:
                    markdown_content += format_toc_item(item, 1)

            markdown_content += "\n---\n\n"

        # Process each chapter
        for item in book.get_items():
            if item.get_type() == ebooklib.ITEM_DOCUMENT:
                chapter_content = item.get_content().decode("utf-8")
                soup = BeautifulSoup(chapter_content, "html.parser")

                # Extract chapter title
                title = soup.find(["h1", "h2", "h3"])
                if title:
                    chapter_title = title.get_text()
                    markdown_content += f"# {chapter_title}\n\n"

                # Process chapter content
                for elem in soup.find_all(
                    ["p", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol"]
                ):
                    if elem.name.startswith("h"):
                        level = int(elem.name[1])
                        markdown_content += f"{'#' * level} {elem.get_text()}\n\n"
                    elif elem.name == "p":
                        markdown_content += f"{elem.get_text()}\n\n"
                    elif elem.name in ["ul", "ol"]:
                        for li in elem.find_all("li"):
                            prefix = "-" if elem.name == "ul" else "1."
                            markdown_content += f"{prefix} {li.get_text()}\n"
                        markdown_content += "\n"

                markdown_content += "---\n\n"

        logger.debug("EPUB to Markdown conversion completed.")
        return markdown_content, book  # Return book object too

    except ValueError as e:
        if _is_epub_archive_limit_error(e):
            raise
        logger.exception(f"Error converting EPUB to Markdown: {str(e)}")
        return f"# Error converting EPUB\n\n{e}", book
    except Exception as e:
        logger.exception(f"Error converting EPUB to Markdown: {str(e)}")
        # Still return None for the book object on error
        return (
            f"# Error converting EPUB\n\n{e}",
            book,
        )  # Return error message and potentially None book


def extract_epub_metadata_from_epub_obj(
    book: "epub.EpubBook",
) -> Tuple[Optional[str], Optional[str]]:
    """
    Extracts title and author directly from an `ebooklib.epub.EpubBook` object's metadata.

    It queries the Dublin Core (DC) metadata fields for 'title' and 'creator'.

    Args:
        book ('epub.EpubBook'): The `ebooklib` book object from which to extract metadata.

    Returns:
        Tuple[Optional[str], Optional[str]]: A tuple containing the extracted
        title (or None if not found or an error occurs) and author (or None
        if not found or an error occurs).
    """
    title = None
    author = None
    try:
        metadata = book.get_metadata("DC", "title")
        if metadata:
            title = metadata[0][0]
    except Exception:
        logger.debug("Could not extract DC:title metadata.")

    try:
        metadata = book.get_metadata("DC", "creator")
        if metadata:
            # Often creators are listed with attributes like {'role': 'aut'}
            if isinstance(metadata[0], tuple) and len(metadata[0]) > 0:
                author = metadata[0][0]
            else:  # Fallback if it's just a simple string
                author = str(metadata[0])
    except Exception:
        logger.debug("Could not extract DC:creator metadata.")

    return title, author


#
# End of File Conversion Functions
############################################################


############################################################
#
# epub parsing Functions


def read_epub_filtered(epub_path) -> Tuple[str, Optional["epub.EpubBook"]]:
    if not EBOOKLIB_AVAILABLE:
        raise ImportError(
            "ebooklib not available. Install with: pip install tldw_chatbook[ebook]"
        )
    """
    Reads an EPUB file by following its spine, attempting to skip known front matter.

    This function aims to extract the main content of the book by iterating
    through the EPUB's spine (reading order). It uses a predefined list of
    common front matter filenames (e.g., "cover", "titlepage", "copyright")
    to skip these sections. The Table of Contents (TOC) is generally preserved
    if not explicitly in the skip list.
    Extracted text from HTML content is cleaned to minimize empty whitespace and
    format headings and lists into a readable plain text/markdown-like structure.

    Args:
        epub_path (str): Path to the .epub file.

    Returns:
        Tuple[str, Optional['epub.EpubBook']]: A tuple containing:
            - str: The cleaned-up text string of the book's main content.
                   Returns an empty string if parsing fails or no content is extracted.
            - Optional['epub.EpubBook']: The `ebooklib.epub.EpubBook` object if the EPUB
                   was successfully read, otherwise None.
    """
    book = None
    try:
        book = _read_epub_checked(epub_path)

        # Known front-matter filenames to skip, except we want to keep
        # the actual "toc" if it is meaningful. Adjust as needed.
        # NOTE: Filenames vary across publishers, so you may need to
        # add or remove items from this set.
        skip_front_matter = {
            "cover",
            "titlepage",
            "copy",
            "copyright",
            "colophon",
            "upgrade",
            # "toc",    # Do NOT skip if you want to keep the TOC
            "notice",
            "legal",
            "license",
            # "nav"
        }

        all_text_segments = []

        # B27: ebooklib's ``get_item_with_id`` is a LINEAR scan over
        # ``book.get_items()``, so resolving every spine entry through it cost
        # O(spine x items) per extraction. Build the ``{id: item}`` map once
        # instead; ``setdefault`` preserves the helper's first-match-wins
        # contract (and a missing id still yields ``None`` downstream).
        items_by_id: Dict[str, Any] = {}
        for _item in book.get_items():
            items_by_id.setdefault(_item.id, _item)

        # The spine is the main reading order of the EPUB.
        for itemref in book.spine:
            # itemref is typically ('idref', {})
            item_id = itemref[0]
            item = items_by_id.get(item_id)

            if item.get_type() != ebooklib.ITEM_DOCUMENT:
                # Not an HTML/xHTML document, skip
                continue

            # Check if filename suggests front matter we want to skip
            filename_lower = item.file_name.lower()
            if any(name in filename_lower for name in skip_front_matter):
                logger.debug(f"Skipping front matter: {item.file_name}")
                continue

            # Otherwise, parse and extract text
            content = item.get_content().decode("utf-8", errors="replace")
            soup = BeautifulSoup(content, "html.parser")

            # You can adjust which tags to extract
            # (h1..h6, p, lists, etc.)
            # We'll gather them in reading order:
            text_chunks = []
            for elem in soup.find_all(
                ["h1", "h2", "h3", "h4", "h5", "h6", "p", "ul", "ol"]
            ):
                # Clean up the text
                text = elem.get_text().strip()

                # Skip truly empty or whitespace-only text
                if not text:
                    continue

                # For headings:
                if elem.name in ["h1", "h2", "h3", "h4", "h5", "h6"]:
                    # You might format headings in some special way:
                    level = int(elem.name[1])  # e.g., h2 -> 2
                    text_chunks.append(("#" * level) + " " + text)
                # For paragraphs
                elif elem.name == "p":
                    text_chunks.append(text)
                # For lists
                elif elem.name in ["ul", "ol"]:
                    # Distinguish bullet vs numbered list
                    bullet = "-" if elem.name == "ul" else "1."
                    for li in elem.find_all("li"):
                        li_text = li.get_text().strip()
                        if li_text:
                            text_chunks.append(f"{bullet} {li_text}")

            # Join everything from this item with double newlines
            # (or single newline, whichever you prefer)
            item_text = "\n\n".join(text_chunks)
            # Skip adding if there's nothing left
            if item_text.strip():
                all_text_segments.append(item_text)

        # Combine all items in the spine
        full_text = "\n\n".join(all_text_segments)

        full_text = re.sub(r"[ \t]+", " ", full_text)  # collapse multiple spaces
        full_text = re.sub(
            r"\n\s*\n+", "\n\n", full_text
        )  # collapse multiple blank lines
        return full_text, book  # Return book object

    except ValueError as e:
        if _is_epub_archive_limit_error(e):
            raise
        logger.exception(f"Failed to parse EPUB: {str(e)}")
        return "", book
    except Exception as e:
        logger.exception(f"Failed to parse EPUB: {str(e)}")
        return "", book  # Return empty string and potentially None book


def read_epub(file_path) -> Tuple[str, Optional["epub.EpubBook"]]:
    """
    Reads and extracts text from an EPUB file, cleaning up messy spacing.

    This function iterates through all document items in the EPUB, extracts
    text from headings (h1-h6) and paragraphs (p), and formats them into
    a single string. Headings are prefixed with Markdown-style '#' characters.
    The resulting text undergoes whitespace normalization.

    Args:
        file_path (str): Path to the EPUB file.

    Returns:
        Tuple[str, Optional['epub.EpubBook']]: A tuple containing:
            - str: The cleaned text content extracted from the EPUB.
            - Optional['epub.EpubBook']: The `ebooklib.epub.EpubBook` object if
                   successfully read.

    Raises:
        ValueError: If the EPUB file is invalid, corrupted, or cannot be parsed
                    by `ebooklib` (this wraps `ebooklib.epub.EpubException`).
        RuntimeError: For other unexpected errors encountered during the EPUB
                      reading process.
    """
    book = None
    try:
        logger.info(f"Reading EPUB file from {file_path}")
        book = _read_epub_checked(file_path)

        all_paragraphs = []

        for item in book.get_items():
            if item.get_type() == ebooklib.ITEM_DOCUMENT:
                html_content = item.get_content().decode("utf-8", errors="replace")
                soup = BeautifulSoup(html_content, "html.parser")

                # Extract headings and paragraphs (no nested loop!)
                for elem in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p"]):
                    raw_text = " ".join(elem.stripped_strings)
                    if not raw_text.strip():
                        continue

                    if elem.name.startswith("h"):
                        # e.g. 'h2' -> level=2
                        level = int(elem.name[-1])
                        cleaned = f"{'#' * level} {raw_text}"
                    else:
                        cleaned = raw_text

                    all_paragraphs.append(cleaned)

        # Join all paragraphs with two newlines
        text = "\n\n".join(all_paragraphs)

        # Collapse multiple spaces
        text = re.sub(r"[ \t]+", " ", text)
        # Collapse multiple blank lines into just one
        text = re.sub(r"\n\s*\n+", "\n\n", text)

        logger.debug("EPUB content extraction completed (cleaned).")
        return text, book
    except ValueError as exc:
        if _is_epub_archive_limit_error(exc):
            raise
        raise RuntimeError(f"Unexpected error reading EPUB: {exc}") from exc
    except ebooklib.epub.EpubException as epub_err:  # Catch specific epub errors
        logger.opt(exception=True).error(
            f"Ebooklib error reading EPUB {file_path}: {epub_err}"
        )
        # Reraise as ValueError for process_epub to catch nicely
        raise ValueError(f"Invalid or corrupted EPUB file: {epub_err}") from epub_err
    except Exception as e:
        logger.exception(f"Error reading EPUB file: {str(e)}")
        # Re-raise or return error indication
        # Reraise as a generic error
        raise RuntimeError(f"Unexpected error reading EPUB: {e}") from e


#
# End of epub parsing Functions
############################################################


############################################################
#
# epub Processing Functions


def xml_to_markdown(element, level=0):
    # ... (keep existing implementation - seems DB free) ...
    """
    Recursively converts an XML element and its children to a Markdown string.

    Each element's tag name is converted to a Markdown heading (level increases
    with XML depth). Text content of elements and their tail text (text following
    a child element) are included. Attributes are currently commented out but
    can be enabled.

    Args:
        element (xml.etree.ElementTree.Element or defusedxml.ElementTree.Element):
            The XML element to convert.
        level (int, optional): The current depth in the XML tree, used to
            determine Markdown heading levels. Starts at 0 for the root.
            Defaults to 0.

    Returns:
        str: The Markdown representation of the XML element and its descendants.
    """
    markdown = ""
    tag = element.tag.split("}")[-1]  # Clean namespace if present

    # Add element name as heading (maybe simplify this)
    if level > 0 and tag:
        markdown += f"{'#' * min(level + 1, 6)} {tag}\n\n"  # Start headings at level 2

    # Add element text if it exists
    if element.text and element.text.strip():
        markdown += f"{element.text.strip()}\n\n"

    # Add attributes (optional, could be noisy)
    # if element.attrib:
    #     markdown += "Attributes:\n"
    #     for k, v in element.attrib.items():
    #         markdown += f"- **{k}:** {v}\n"
    #     markdown += "\n"

    # Process child elements
    for child in element:
        markdown += xml_to_markdown(child, level + 1)

    # Add tail text if exists (text after a child element)
    if element.tail and element.tail.strip():
        markdown += f"{element.tail.strip()}\n\n"

    return markdown


def opml_to_markdown(root):
    # ... (keep existing implementation - seems DB free) ...
    """
    Converts an OPML (Outline Processor Markup Language) XML structure to Markdown.

    Extracts the main title from the `<head><title>` element and then processes
    each `<outline>` element in the `<body>` into a Markdown nested list.
    It prefers the 'text' attribute of an outline item, falling back to 'title'.

    Args:
        root (xml.etree.ElementTree.Element or defusedxml.ElementTree.Element):
            The root element of the OPML XML tree.

    Returns:
        str: The Markdown representation of the OPML outline.
    """
    markdown = ""
    head = root.find("head")
    if head is not None:
        title_elem = head.find("title")
        if title_elem is not None and title_elem.text:
            markdown += f"# {title_elem.text.strip()}\n\n"

    markdown += "## Outline\n\n"  # Changed from Table of Contents

    def process_outline(outline_element, current_level=0):
        result = ""
        # Find direct child 'outline' elements
        for item in outline_element.findall("./outline"):
            text = item.get(
                "text", item.get("title", "")
            )  # Prefer 'text', fallback to 'title'
            if text:
                result += f"{'  ' * current_level}- {text}\n"
            # Recursively process children of this item
            result += process_outline(item, current_level + 1)
        return result

    body = root.find("body")
    if body is not None:
        markdown += process_outline(body)

    return markdown


def process_epub(
    file_path: str,
    title_override: Optional[str] = None,
    author_override: Optional[str] = None,
    keywords: Optional[List[str]] = None,
    custom_prompt: Optional[str] = None,
    system_prompt: Optional[str] = None,
    perform_chunking: bool = True,
    chunk_options: Optional[Dict[str, Any]] = None,
    # Removed custom_chapter_pattern - should be inside chunk_options if needed
    perform_analysis: bool = False,
    api_name: Optional[str] = None,
    api_key: Optional[str] = None,
    keyless_ok: bool = False,
    summarize_recursively: bool = False,
    extraction_method: str = "filtered",  # 'markdown', 'filtered', 'basic'
    include_toc: bool = True,
    unsupported_options: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Processes an EPUB file: extracts content & metadata, chunks, and optionally summarizes.
    Returns a dictionary with processed data, status, and errors. *No DB interaction.*

    This function is designed to be database-agnostic. It handles file reading,
    metadata extraction (with overrides), content chunking using specified options,
    and optional summarization/analysis of the content or chunks via an external
    `analyze` function.

    Args:
        file_path (str): Path to the EPUB file.
        title_override (Optional[str], optional): User-provided title to override
            metadata extracted from the EPUB. Defaults to None.
        author_override (Optional[str], optional): User-provided author to override
            metadata extracted from the EPUB. Defaults to None.
        keywords (Optional[List[str]], optional): A list of keywords to associate
            with the book. Defaults to None, resulting in an empty list.
        custom_prompt (Optional[str], optional): Custom user prompt to be used
            for summarization if `perform_analysis` is True. Defaults to None.
        system_prompt (Optional[str], optional): System prompt (e.g., instructions
            for the LLM) to be used for summarization. Defaults to None.
        perform_chunking (bool, optional): If True, the extracted content is chunked.
            Defaults to True. If False, the entire content is treated as a single chunk.
        chunk_options (Optional[Dict[str, Any]], optional): Dictionary of options for
            the chunking process. Examples:
            `{'method': 'ebook_chapters', 'max_size': 1500, 'overlap': 200}`.
            If 'method' is 'ebook_chapters', it uses chapter-based chunking.
            Other methods like 'recursive', 'fixed_size' can also be specified.
            Defaults to `{'method': 'ebook_chapters', 'max_size': 1500, 'overlap': 200}`.
        perform_analysis (bool, optional): If True, summarization/analysis is performed
            on the chunks (or the whole content if not chunked). Requires `api_name`
            and `api_key`. Defaults to False.
        api_name (Optional[str], optional): Name of the API/model to use for summarization
            (e.g., "openai_gpt3.5_turbo"). Required if `perform_analysis` is True.
            Defaults to None.
        api_key (Optional[str], optional): API key for the summarization service.
            Required if `perform_analysis` is True. Defaults to None.
        keyless_ok (bool, optional): Explicit opt-in allowing analysis
            WITHOUT an ``api_key`` (keyless local providers). Set only by
            the Library ingest seam after provider readiness confirmed
            keyless-ready; direct callers keep the historical
            no-key => silent-skip contract. Defaults to False.
        summarize_recursively (bool, optional): If True, `perform_analysis` is True,
            and multiple chunks are generated and summarized, their individual summaries
            are combined and then summarized again to create a final overall summary.
            Defaults to False.
        extraction_method (str, optional): Method to use for extracting content from
            the EPUB. Options are:
            - 'markdown': Converts EPUB to full Markdown including TOC (uses `epub_to_markdown`).
            - 'filtered': Reads EPUB spine, skips front matter, cleans text (uses `read_epub_filtered`).
            - 'basic': Reads all document items, extracts Hx/P tags (uses `read_epub`).
            Defaults to 'filtered'. If the chosen method fails, it attempts a fallback to 'basic'.
        include_toc (bool, optional): When ``extraction_method`` is ``'markdown'``,
            include the table of contents in the extracted text. Defaults to ``True``.
        unsupported_options (List[str], optional): Warnings for per-type options
            that are not yet implemented; appended to ``warnings`` if present.

    Returns:
        Dict[str, Any]: A dictionary containing the processing results. Keys include:
            - "status" (str): "Success", "Warning" (if non-critical issues occurred), or "Error".
            - "input_ref" (str): The input `file_path`.
            - "processing_source" (str): The `file_path` that was processed.
            - "media_type" (str): Always "ebook".
            - "content" (Optional[str]): The extracted text content from the EPUB.
            - "metadata" (Dict):
                - "title" (Optional[str]): Final title (override, extracted, or filename).
                - "author" (Optional[str]): Final author (override, extracted, or "Unknown").
                - "raw" (Optional[Dict]): Raw metadata from the `ebooklib` object.
                - "source_filename" (str): Original filename of the EPUB.
            - "chunks" (Optional[List[Dict]]): List of chunk dictionaries. Each chunk dict
              contains 'text' (str) and 'metadata' (dict, which may include chunk_index,
              analysis if summarized per chunk, etc.). `None` if chunking fails catastrophically
              or if no content was extracted.
            - "analysis" (Optional[str]): The final summary/analysis result for the entire book.
              `None` if `perform_analysis` was False or failed.
            - "keywords" (List[str]): The list of keywords passed in or an empty list.
            - "error" (Optional[str]): An error message if `status` is "Error".
            - "warnings" (Optional[List[str]]): A list of warning messages if `status` is "Warning".
              `None` if no warnings.
            - "analysis_details" (Dict): Information about the summarization process, like
              model used, if prompts were used, and if recursion was applied.
            - "parser_used" (Optional[str]): Name of the EPUB parser function actually used,
              especially if a fallback occurred (e.g., "read_epub (fallback)").
    """
    start_time = datetime.now()
    result: Dict[str, Any] = {
        "status": "Pending",
        "input_ref": file_path,
        "processing_source": file_path,
        "media_type": "ebook",
        "content": None,
        "metadata": {"title": None, "author": None, "raw": None},
        "chunks": None,
        "analysis": None,  # Renamed from summary for consistency
        "keywords": keywords or [],
        "error": None,
        "warnings": [],  # Initialize as list
        "analysis_details": {  # Initialize
            "analysis_model": api_name if perform_analysis else None,
            "custom_prompt_used": custom_prompt if perform_analysis else None,
            "system_prompt_used": system_prompt if perform_analysis else None,
            "summarized_recursively": summarize_recursively
            if perform_analysis
            else False,
        },
    }
    log_counter(
        "epub_processing_attempt",
        labels={"file_path": file_path, "extractor": extraction_method},
    )

    if unsupported_options:
        result["warnings"].append(
            "Ignored unsupported ebook ingestion option(s): "
            + ", ".join(unsupported_options)
        )

    extracted_text: Optional[str] = None
    ebook_obj: Optional["epub.EpubBook"] = None

    try:
        file_path = str(_validate_epub_archive(file_path))
        logger.info(
            f"Processing EPUB file from {file_path} using extractor '{extraction_method}'"
        )
        log_counter("epub_processing_attempt", labels={"file_path": file_path})

        # 1. Extract Content and Metadata
        extracted_text = ""
        ebook_obj = None
        extractor_func: Optional[callable] = None

        if extraction_method == "markdown":
            extractor_func = lambda path: epub_to_markdown(
                path, include_toc=include_toc
            )
        elif extraction_method == "filtered":
            extractor_func = read_epub_filtered
        else:
            extractor_func = read_epub  # Default fallback

        try:
            extracted_text, ebook_obj = extractor_func(file_path)
        except (
            ValueError
        ) as primary_extract_err:  # Catch specific errors raised by readers
            logger.warning(
                f"Extractor '{extraction_method}' failed for {file_path}: {primary_extract_err}. Trying basic read_epub."
            )
            result["warnings"].append(
                f"Extraction method '{extraction_method}' failed, used basic fallback."
            )
            result["parser_used"] = "read_epub (fallback)"  # Indicate fallback
            try:
                extracted_text, ebook_obj = read_epub(file_path)  # Fallback attempt
            except (ValueError, RuntimeError) as fallback_err:
                # If fallback also fails, it's a critical error
                raise ValueError(
                    f"Failed to extract text from EPUB '{Path(file_path).name}' even with fallback: {fallback_err}"
                ) from fallback_err
        except Exception as primary_extract_err:  # Catch unexpected errors
            logger.opt(exception=True).warning(
                f"Unexpected error with extractor '{extraction_method}' for {file_path}: {primary_extract_err}. Trying basic read_epub."
            )
            result["warnings"].append(
                f"Extraction method '{extraction_method}' failed (unexpected), used basic fallback."
            )
            result["parser_used"] = "read_epub (fallback)"
            try:
                extracted_text, ebook_obj = read_epub(file_path)  # Fallback attempt
            except (ValueError, RuntimeError) as fallback_err:
                raise ValueError(
                    f"Failed to extract text from EPUB '{Path(file_path).name}' even with fallback: {fallback_err}"
                ) from fallback_err

        if not extracted_text or ebook_obj is None:
            # This should ideally be caught by exceptions above, but double-check
            raise ValueError(
                f"EPUB extraction yielded no text or book object for '{Path(file_path).name}'."
            )

        result["content"] = extracted_text
        logger.debug(f"Extracted EPUB content. Length: {len(extracted_text)}")

        # Extract metadata from ebooklib object
        meta_title, meta_author = extract_epub_metadata_from_epub_obj(ebook_obj)

        # Get filename stem for fallback title
        file_path_obj = Path(file_path)
        filename_stem = file_path_obj.stem

        # Prioritize overrides, then metadata, then filename/default
        final_title = title_override or meta_title or filename_stem
        final_author = author_override or meta_author or "Unknown"

        result["metadata"] = {
            "title": final_title,
            "author": final_author,
            "raw": ebook_obj.metadata,
            "source_filename": file_path_obj.name,
        }
        logger.debug(f"Final metadata - Title: {final_title}, Author: {final_author}")

        # 2. Chunking
        processed_chunks = None
        if perform_chunking:
            effective_chunk_options = chunk_options or {}
            # Default to ebook_chapters for EPUBs unless specified otherwise in chunk_options.
            # This method name must match one of the methods handled by Chunker.chunk_text in Chunk_Lib.py
            effective_chunk_options.setdefault("method", "ebook_chapters")  # UPDATED

            # Default size/overlap are used by 'ebook_chapters' for sub-chunking very large chapters,
            # or by other chunking methods if 'method' is overridden in chunk_options.
            effective_chunk_options.setdefault("max_size", 1500)
            effective_chunk_options.setdefault("overlap", 200)

            logger.info(
                f"Chunking ebook content with options: {effective_chunk_options}"
            )
            try:
                # Lazy import to avoid circular dependency.
                # (task-3301 xhigh review round 2, F2) This call was always
                # written for Chunk_Lib's variant -- the one that takes
                # ``chunk_options_dict`` and dispatches ``ebook_chapters`` --
                # but the import pointed at RAG_Search.chunking_service,
                # whose ``(text, options)`` signature made EVERY call a
                # TypeError that the broad except below degraded to one
                # full-text chunk (and whose method allowlist rejects
                # ``ebook_chapters`` outright, so fixing only the kwarg
                # would have left the panel's default choice dead).
                from ..Chunking.Chunk_Lib import improved_chunking_process

                # Use improved_chunking_process, which handles Chunker instantiation and metadata enrichment.
                # It will use the 'method' from effective_chunk_options to dispatch correctly.
                processed_chunks = improved_chunking_process(
                    text=extracted_text,
                    chunk_options_dict=effective_chunk_options,
                    # llm_call_function_for_chunker and llm_api_config_for_chunker can be passed here
                    # if any chunking method requiring LLM calls (like 'rolling_summarize') was to be used.
                    # For 'ebook_chapters', they are not directly needed unless sub-chunking uses an LLM method.
                )

                if (
                    not processed_chunks and extracted_text.strip()
                ):  # If no chunks but text existed
                    logger.warning(
                        f"Chunking (via improved_chunking_process) produced no chunks for {file_path}, though text was present. Using full text as one chunk."
                    )
                    # Fallback to a single chunk with basic metadata if improved_chunking_process returns empty for non-empty text.
                    # This scenario should be rare if _chunk_ebook_by_chapters is robust.
                    processed_chunks = [
                        {
                            "text": extracted_text,
                            "metadata": {
                                "chunk_index": 1,
                                "total_chunks": 1,
                                "chunk_method": "fallback_single_chunk",
                                "error": "Original chunking yielded no results",
                            },
                        }
                    ]
                    result["warnings"].append(
                        "Chunking yielded no results; using full text as a single chunk (fallback)."
                    )
                elif not processed_chunks:  # No chunks and text was empty/whitespace
                    logger.info(
                        f"Chunking produced no chunks for {file_path} (extracted text was empty or whitespace)."
                    )
                    # processed_chunks remains empty or None, which is appropriate.
                else:
                    logger.info(f"Total chunks created: {len(processed_chunks)}")
                    log_histogram(
                        "epub_chunks_created",
                        len(processed_chunks),
                        labels={"file_path": file_path},
                    )

                result["chunks"] = (
                    processed_chunks  # Assign the list of chunk dictionaries
                )

            # Catch all exceptions and handle based on type
            except Exception as e:
                error_class_name = e.__class__.__name__
                if error_class_name == "InvalidChunkingMethodError":
                    logger.opt(exception=True).error(
                        f"Invalid chunking method specified for {file_path}: {e}"
                    )
                    result["warnings"].append(
                        f"Chunking failed (invalid method): {str(e)}"
                    )
                    processed_chunks = [
                        {
                            "text": extracted_text,
                            "metadata": {
                                "chunk_num": 0,
                                "error": f"Chunking failed (invalid method): {str(e)}",
                            },
                        }
                    ]
                    result["chunks"] = processed_chunks
                elif error_class_name == "ChunkingError":
                    logger.opt(exception=True).error(
                        f"ChunkingError during chunking for {file_path}: {e}"
                    )
                    result["warnings"].append(f"Chunking failed: {str(e)}")
                    processed_chunks = [
                        {
                            "text": extracted_text,
                            "metadata": {
                                "chunk_num": 0,
                                "error": f"Chunking failed: {str(e)}",
                            },
                        }
                    ]
                    result["chunks"] = processed_chunks
                else:
                    # Any other unexpected error
                    logger.opt(exception=True).error(
                        f"Unexpected error during chunking for {file_path}: {e}"
                    )
                    result["warnings"].append(f"Chunking failed (unexpected): {str(e)}")
                    # Fallback: use full text as one chunk
                    processed_chunks = [
                        {
                            "text": extracted_text,
                            "metadata": {
                                "chunk_num": 0,
                                "error": f"Chunking failed (unexpected): {str(e)}",
                            },
                        }
                    ]
                    result["chunks"] = processed_chunks

        else:
            # If not chunking, create a single chunk containing the whole text
            # The metadata structure should be consistent with what improved_chunking_process would provide for a single chunk.
            processed_chunks = [
                {
                    "text": extracted_text,
                    "metadata": {
                        "chunk_index": 1,
                        "total_chunks": 1,
                        "chunk_method": "none",  # Indicate no method was applied
                        "relative_position": 0.0,
                        "language": "unknown",  # Or detect language if important even when not chunking
                    },
                }
            ]
            result["chunks"] = processed_chunks
            logger.info("Chunking disabled. Using full text as one chunk.")

        # 3. Summarization / Analysis
        final_analysis = None  # Renamed for consistency
        # (task-3301, amended by the xhigh review round / F8) Keyless local
        # providers analyze without a credential ONLY behind the explicit
        # ``keyless_ok`` opt-in the Library ingest seam sets after
        # readiness said keyless-ready. Direct callers passing ``api_name``
        # without a key keep the historical silent skip -- the fully
        # key-free gate let ``analyze()`` fall back to config credentials:
        # unrequested spend.
        from .analysis_gate import analysis_credentials_ok

        if (
            perform_analysis
            and api_name
            and analysis_credentials_ok(api_key, keyless_ok)
            and processed_chunks
        ):
            from ..LLM_Calls.Summarization_General_Lib import analyze

            logger.info(
                f"Summarization enabled for {len(processed_chunks)} chunks of EPUB '{final_title}'."
            )
            log_counter(
                "epub_summarization_attempt",
                value=len(processed_chunks),
                labels={"file_path": file_path, "api_name": api_name},
            )
            chunk_summaries = []
            summarized_chunks_for_result = []  # Keep track of chunks with summaries added

            # --- B14: bounded-concurrency per-chunk analysis ---
            # The LLM calls fan out under a small thread pool; every piece of
            # observable state (``chunk_summaries``, per-chunk metadata,
            # ``result["warnings"]``) is assembled back serially in chunk
            # order below, so the result is identical to the historical serial
            # loop -- only wall time changes. The per-chunk error isolation
            # (marker metadata + warning, never an abort) lives inside
            # ``_analyze_chunk`` exactly where the serial loop's try/except
            # used to be.
            from .analysis_concurrency import analyze_chunks_concurrently

            _epub_chunk_texts = [
                chunk_dict.get("text", "") for chunk_dict in processed_chunks
            ]
            _batch_error_pairs: List[Any] = []  # (marker id, exception), worker-thread appends
            _batch_error_lock = threading.Lock()

            def _analyze_chunk(text: str) -> str:
                # Mirrors the serial loop's per-chunk isolation: a failing
                # chunk becomes the same ``[Summarization Error: ...]``
                # marker instead of aborting the batch. The assembly step
                # recovers the exact exception (for the warning text) via the
                # marker's object identity, so a genuine analysis can never be
                # mistaken for an error slot.
                try:
                    # Match expected args for summarize function
                    return analyze(
                        api_name=api_name,
                        input_data=text,
                        custom_prompt_arg=custom_prompt,
                        api_key=api_key,
                        system_message=system_prompt,
                        streaming=False,
                    )
                except Exception as summ_err:
                    marker = f"[Summarization Error: {str(summ_err)}]"
                    with _batch_error_lock:
                        _batch_error_pairs.append((id(marker), summ_err))
                    return marker

            # Indices of chunks with text (empty chunks are never analyzed).
            _nonempty_indices = [i for i, t in enumerate(_epub_chunk_texts) if t]
            _analyses: Dict[int, Any] = {}
            if _nonempty_indices:
                _nonempty_results = analyze_chunks_concurrently(
                    [_epub_chunk_texts[i] for i in _nonempty_indices],
                    _analyze_chunk,
                )
                _analyses = dict(zip(_nonempty_indices, _nonempty_results))
            _error_exc_by_marker_id = dict(_batch_error_pairs)

            # Serial assembly in chunk order (warnings/summaries keep the
            # exact order the serial loop produced).
            for i, chunk_dict in enumerate(
                processed_chunks
            ):  # Iterate over list of dictionaries
                chunk_text = _epub_chunk_texts[i]
                # Preserve existing metadata from chunking, add analysis to it
                chunk_metadata = chunk_dict.get("metadata", {}).copy()  # Work on a copy
                analysis_text = _analyses.get(i) if chunk_text else None

                if chunk_text:
                    summ_err = (
                        _error_exc_by_marker_id.get(id(analysis_text))
                        if analysis_text is not None
                        else None
                    )
                    if summ_err is not None:
                        logger.opt(exception=True).warning(
                            f"Summarization failed for chunk {i + 1}/{len(processed_chunks)} of {file_path}: {summ_err}"
                        )
                        chunk_metadata["analysis"] = analysis_text
                        result["warnings"].append(
                            f"Summarization failed for chunk {i + 1}: {str(summ_err)}"
                        )
                    elif analysis_text and analysis_text.strip():
                        chunk_summaries.append(analysis_text)
                        chunk_metadata["analysis"] = (
                            analysis_text  # Add analysis to chunk metadata
                        )
                    else:
                        chunk_metadata["analysis"] = None
                        logger.debug(
                            f"Summarization yielded empty result for chunk {i + 1}/{len(processed_chunks)} of {file_path}."
                        )

                # Update the chunk dictionary with new/updated metadata
                updated_chunk_dict = {"text": chunk_text, "metadata": chunk_metadata}
                summarized_chunks_for_result.append(updated_chunk_dict)

            result["chunks"] = (
                summarized_chunks_for_result  # Update chunks in result with analysis metadata
            )

            # Combine chunk summaries (potentially recursively)
            if chunk_summaries:
                if summarize_recursively and len(chunk_summaries) > 1:
                    logger.info(
                        f"Performing recursive summarization on {len(chunk_summaries)} chunk summaries for EPUB '{final_title}'."
                    )
                    try:
                        final_analysis = analyze(
                            api_name=api_name,
                            input_data="\n\n---\n\n".join(chunk_summaries),
                            custom_prompt_arg=custom_prompt
                            or "Provide a concise overall summary of the following chapter summaries.",
                            api_key=api_key,
                            system_message=system_prompt,
                            streaming=False,
                        )
                        if not final_analysis or not final_analysis.strip():
                            logger.warning(
                                f"Recursive summarization for {file_path} yielded empty result. Falling back to joined summaries."
                            )
                            final_analysis = "\n\n---\n\n".join(
                                chunk_summaries
                            )  # Fallback
                            result["warnings"].append(
                                "Recursive summarization yielded empty result."
                            )
                        else:
                            log_counter(
                                "epub_recursive_summarization_success",
                                labels={"file_path": file_path},
                            )

                    except Exception as rec_summ_err:
                        logger.opt(exception=True).error(
                            f"Recursive summarization failed for {file_path}: {rec_summ_err}"
                        )
                        final_analysis = (
                            f"[Recursive Summarization Error: {str(rec_summ_err)}]\n\n"
                            + "\n\n---\n\n".join(chunk_summaries)
                        )
                        result["warnings"].append(
                            f"Recursive summarization failed: {str(rec_summ_err)}"
                        )
                        log_counter(
                            "epub_recursive_summarization_error",
                            labels={"file_path": file_path, "error": str(rec_summ_err)},
                        )
                else:
                    # Simple join if not recursive or only one summary
                    final_analysis = "\n\n---\n\n".join(chunk_summaries)
                    if len(chunk_summaries) > 1:
                        logger.info(
                            f"Combined {len(chunk_summaries)} chunk summaries (non-recursive)."
                        )
                    else:
                        logger.info("Using single chunk analysis as final analysis.")

            result["analysis"] = final_analysis  # Store final combined analysis
            log_counter(
                "epub_chunks_summarized",
                value=len(chunk_summaries),
                labels={"file_path": file_path},
            )
            logger.info(f"Summarization processing completed for EPUB '{final_title}'.")

        elif not perform_analysis:
            logger.info(f"Summarization disabled for EPUB '{final_title}'.")
        elif not api_name or not analysis_credentials_ok(api_key, keyless_ok):
            logger.warning(
                f"Summarization skipped for EPUB '{final_title}': API name or key not provided."
            )
        elif not processed_chunks:
            logger.warning(
                f"Summarization skipped for EPUB '{final_title}': No processable chunks available."
            )
        else:
            logger.warning(
                f"Summarization skipped for EPUB '{final_title}' due to unknown condition."
            )

        # Final status determination
        if result[
            "error"
        ]:  # If an error was set before this point (e.g. extraction failed hard)
            result["status"] = "Error"
        elif result["warnings"]:
            result["status"] = "Warning"
        else:
            result["status"] = "Success"

        if (
            result["status"] != "Error"
        ):  # Don't log success/warning if it already failed
            log_counter(
                f"epub_processing_{result['status'].lower()}",
                labels={"file_path": file_path},
            )

    except FileNotFoundError:
        logger.error(f"EPUB file not found: {file_path}")
        result["status"] = "Error"
        result["error"] = "File not found"
        log_counter(
            "epub_processing_error",
            labels={"file_path": file_path, "error": "FileNotFoundError"},
        )
    except ValueError as ve:  # Catch errors from extraction/parsing
        logger.error(
            f"Value error processing EPUB {file_path}: {str(ve)}"
        )  # Don't need full trace for expected parse errors
        result["status"] = "Error"
        result["error"] = str(ve)
        log_counter(
            "epub_processing_error",
            labels={"file_path": file_path, "error": "ValueError"},
        )
    except RuntimeError as rterr:  # Catch critical runtime errors from extraction
        logger.opt(exception=True).error(
            f"RuntimeError processing EPUB {file_path}: {str(rterr)}"
        )
        result["status"] = "Error"
        result["error"] = str(rterr)
        log_counter(
            "epub_processing_error",
            labels={"file_path": file_path, "error": "RuntimeError"},
        )
    except Exception as e:
        logger.exception(f"Unexpected error processing EPUB {file_path}: {str(e)}")
        result["status"] = "Error"
        result["error"] = f"Unexpected processing error: {str(e)}"
        log_counter(
            "epub_processing_error",
            labels={"file_path": file_path, "error": type(e).__name__},
        )

    end_time = datetime.now()
    processing_time = (end_time - start_time).total_seconds()
    # Ensure status for logger duration is the final one
    log_histogram(
        "epub_processing_duration",
        processing_time,
        labels={"file_path": file_path, "status": result["status"]},
    )

    # Final logger
    if result["status"] == "Success":
        logger.info(
            f"Successfully processed EPUB: {result.get('metadata', {}).get('title', file_path)} in {processing_time:.2f}s"
        )
    elif result["status"] == "Warning":
        logger.warning(
            f"Processed EPUB with warnings: {result.get('metadata', {}).get('title', file_path)} in {processing_time:.2f}s. Warnings: {result['warnings']}"
        )
    else:  # Error status
        logger.error(
            f"Failed to process EPUB: {file_path} in {processing_time:.2f}s. Error: {result.get('error', 'Unknown')}"
        )

    # Ensure warnings list is None if empty for cleaner JSON output
    if not result["warnings"]:
        result["warnings"] = None

    return result


############################################################
# ZIP Processing Function (DB-Free)


def process_zip_of_epubs(
    zip_file_path: str,
    keywords: Optional[List[str]] = None,
    # Pass all other relevant options down to process_epub
    **epub_options,  # Collects title_override, author_override, perform_chunking, chunk_options etc.
) -> List[Dict[str, Any]]:
    """
    Processes a ZIP file containing multiple EPUB files.

    Extracts each EPUB file from the ZIP archive into a temporary directory
    and then processes it using the `process_epub` function, passing along
    any provided `keywords` and `**epub_options`.

    This function is designed to be database-agnostic.

    Args:
        zip_file_path (str): Path to the ZIP file.
        keywords (Optional[List[str]], optional): Base keywords to apply to all
            EPUBs found within the ZIP. These will be passed to `process_epub`.
            Defaults to None.
        **epub_options (Any): Arbitrary keyword arguments that will be passed
            directly to the `process_epub` function for each EPUB file.
            Examples: `title_override`, `author_override`, `perform_chunking`,
            `chunk_options`, `perform_analysis`, `api_name`, `api_key`, etc.

    Returns:
        List[Dict[str, Any]]: A list where each item is the result dictionary
        from `process_epub` for a single EPUB file.
        If the ZIP file itself is invalid, cannot be extracted, or an error occurs
        during the ZIP handling phase, a list containing a single error dictionary
        pertaining to the ZIP file operation will be returned.
        If no .epub files are found in the ZIP, a list with a warning result
        for the ZIP file is returned.
    """
    results = []
    temp_dir_path_obj = None
    try:
        # Use context manager for reliable cleanup
        with tempfile.TemporaryDirectory(prefix="epub_zip_") as temp_dir:
            temp_dir_path_obj = Path(temp_dir)
            logger.info(
                f"Extracting ZIP file {zip_file_path} to temporary directory {temp_dir_path_obj}"
            )
            log_counter("zip_processing_attempt", labels={"zip_path": zip_file_path})

            try:
                with zipfile.ZipFile(zip_file_path, "r") as zip_ref:
                    epub_files = _safe_extract_epubs_from_zip(zip_ref, temp_dir_path_obj)
            except zipfile.BadZipFile as zip_err:
                logger.error(f"Invalid ZIP file: {zip_file_path} - {zip_err}")
                # Return a single error result for the whole zip
                return [
                    {
                        "status": "Error",
                        "input_ref": zip_file_path,
                        "media_type": "zip",
                        "error": f"Invalid or corrupted ZIP file: {zip_err}",
                    }
                ]
            except Exception as extract_err:
                logger.opt(exception=True).error(
                    f"Failed to extract ZIP file {zip_file_path}: {extract_err}"
                )
                return [
                    {
                        "status": "Error",
                        "input_ref": zip_file_path,
                        "media_type": "zip",
                        "error": f"Failed to extract ZIP file: {extract_err}",
                    }
                ]

            log_histogram(
                "epub_files_in_zip", len(epub_files), labels={"zip_path": zip_file_path}
            )
            logger.info(f"Found {len(epub_files)} EPUB files in ZIP.")

            if not epub_files:
                results.append(
                    {
                        "status": "Warning",
                        "input_ref": zip_file_path,
                        "media_type": "zip",
                        "warnings": ["No .epub files found within the ZIP archive."],
                        "error": None,
                    }
                )

            for epub_path in epub_files:
                epub_filename = epub_path.name
                logger.info(
                    f"Processing EPUB file '{epub_filename}' extracted from ZIP."
                )
                try:
                    # Call the refactored process_epub
                    # Pass keywords and unpack other options collected in epub_options
                    result = process_epub(
                        file_path=str(epub_path),
                        keywords=keywords,
                        **epub_options,  # Pass title_override, perform_analysis etc.
                    )
                    # Add zip source info for clarity
                    result["source_zip"] = zip_file_path
                    result["original_filename_in_zip"] = epub_filename
                    # processing_source is already set to epub_path by process_epub
                    results.append(result)
                except Exception as single_epub_err:
                    # Catch errors during the processing of a single epub from the zip
                    logger.exception(
                        f"Error processing '{epub_filename}' from zip {zip_file_path}: {single_epub_err}"
                    )
                    results.append(
                        {
                            "status": "Error",
                            "input_ref": epub_filename,  # Use filename within zip as ref
                            "processing_source": str(epub_path),
                            "media_type": "ebook",
                            "error": f"Failed processing from ZIP: {single_epub_err}",
                            "source_zip": zip_file_path,
                            "original_filename_in_zip": epub_filename,
                            # Add other default fields for consistency
                            "content": None,
                            "metadata": None,
                            "chunks": None,
                            "analysis": None,
                            "keywords": keywords or [],
                            "warnings": None,
                            "analysis_details": None,
                        }
                    )

            logger.info(
                f"Completed processing all EPUB files in the ZIP: {zip_file_path}"
            )
            log_counter("zip_processing_success", labels={"zip_path": zip_file_path})

    except Exception as e:
        # Catch errors related to Temp dir creation or other unexpected issues
        logger.exception(f"Error processing ZIP file {zip_file_path}: {str(e)}")
        log_counter(
            "zip_processing_error", labels={"zip_path": zip_file_path, "error": str(e)}
        )
        # Return a single error result for the whole zip if setup fails
        return [
            {
                "status": "Error",
                "input_ref": zip_file_path,
                "media_type": "zip",
                "error": f"Error processing ZIP file itself: {str(e)}",
            }
        ]

    return results


############################################################
# Markup / Plain Text Processing Function (DB-Free - for next step)


def _process_markup_or_plain_text(
    file_path: str,
    file_type: str,  # 'html', 'xml', 'opml', 'text'
    title_override: Optional[str] = None,
    author_override: Optional[str] = None,
    keywords: Optional[List[str]] = None,
    perform_chunking: bool = True,
    chunk_options: Optional[Dict[str, Any]] = None,
    perform_analysis: bool = False,
    api_name: Optional[str] = None,
    api_key: Optional[str] = None,
    keyless_ok: bool = False,
    custom_prompt: Optional[str] = None,
    system_prompt: Optional[str] = None,
    summarize_recursively: bool = False,
) -> Dict[str, Any]:
    """
    Internal helper to process HTML, XML, OPML, or plain text files.

    This function reads the specified file, converts its content to Markdown
    (if applicable, e.g., for HTML, XML, OPML), extracts basic metadata,
    optionally chunks the content, and optionally performs summarization/analysis.
    It is designed to be database-agnostic.

    Args:
        file_path (str): Path to the input file.
        file_type (str): The type of the file. Must be one of 'html', 'xml',
                         'opml', or 'text'.
        title_override (Optional[str], optional): User-provided title. Defaults to None.
        author_override (Optional[str], optional): User-provided author. Defaults to None.
        keywords (Optional[List[str]], optional): List of keywords. Defaults to None.
        perform_chunking (bool, optional): Whether to chunk the content. Defaults to True.
        chunk_options (Optional[Dict[str, Any]], optional): Options for chunking,
            e.g., `{'method': 'recursive', 'max_size': 1000, 'overlap': 200}`.
            Defaults to `{'method': 'recursive', ...}`.
        perform_analysis (bool, optional): Whether to perform summarization.
            Requires `api_name` and `api_key`. Defaults to False.
        api_name (Optional[str], optional): API name for summarization. Defaults to None.
        api_key (Optional[str], optional): API key for summarization. Defaults to None.
        custom_prompt (Optional[str], optional): Custom prompt for summarization. Defaults to None.
        system_prompt (Optional[str], optional): System prompt for summarization. Defaults to None.
        summarize_recursively (bool, optional): If True and multiple chunks are
            summarized, their summaries are combined and summarized again. Defaults to False.

    Returns:
        Dict[str, Any]: A dictionary containing processing results, structured similarly
        to `process_epub`'s output, with keys like "status", "input_ref", "content",
        "metadata", "chunks", "analysis", "error", "warnings".
        "media_type" will reflect the `file_type` (e.g., "html", "xml").
        "source_format" will also be set to `file_type`.

    Raises:
        ValueError: If `file_type` is unsupported, or if content extraction/parsing
                    fails for the given file type (e.g., malformed XML).
                    These are typically caught and returned in the result dict.
    """
    start_time = datetime.now()
    # Initialize title for logger, ensuring it's always defined
    # It will be refined later if processing is successful.
    final_title_for_logger = Path(file_path).name

    media_type = (
        file_type if file_type in ["html", "xml", "opml", "text"] else "document"
    )
    result: Dict[str, Any] = {
        "status": "Pending",
        "input_ref": file_path,
        "processing_source": file_path,
        "media_type": media_type,
        "source_format": file_type,
        "content": None,
        "metadata": {"title": None, "author": None, "raw": None},
        "chunks": None,
        "analysis": None,
        "keywords": keywords or [],
        "error": None,
        "warnings": [],
        "analysis_details": {
            "analysis_model": api_name if perform_analysis else None,
            "custom_prompt_used": custom_prompt if perform_analysis else None,
            "system_prompt_used": system_prompt if perform_analysis else None,
            "summarized_recursively": summarize_recursively
            if perform_analysis
            else False,
        },
    }
    log_counter(f"{file_type}_processing_attempt", labels={"file_path": file_path})

    markdown_content: Optional[str] = None
    extracted_title: Optional[str] = None
    extracted_author: str = "Unknown"
    raw_metadata: Dict[str, Any] = {}

    try:
        logger.info(f"Processing {file_type} file from {file_path}")
        file_path_obj = Path(file_path)
        filename_stem = file_path_obj.stem
        final_title_for_logger = filename_stem  # Refine with stem if path is valid

        # 1. Read and Convert Content
        if file_type == "html":
            if not HTML2TEXT_AVAILABLE:
                raise ImportError(
                    "html2text not available. Install with: pip install tldw_chatbook[ebook]"
                )
            h = html2text.HTML2Text()
            h.ignore_links = False
            h.body_width = 0
            try:
                with open(file_path, "r", encoding="utf-8") as file:
                    html_content = file.read()
                markdown_content = h.handle(html_content)
                if BS4_AVAILABLE:
                    soup = BeautifulSoup(html_content, "html.parser")
                    title_tag = soup.find("title")
                else:
                    title_tag = None
                extracted_title = (
                    title_tag.string.strip() if title_tag and title_tag.string else None
                )
                if BS4_AVAILABLE and soup:
                    meta_author_tag = soup.find("meta", attrs={"name": "author"})
                    if meta_author_tag and meta_author_tag.get("content"):
                        extracted_author = meta_author_tag["content"].strip()
                    else:
                        extracted_author = None
                else:
                    extracted_author = None
                raw_metadata = {
                    "html_title": extracted_title,
                    "html_author": extracted_author,
                }
            except Exception as html_err:
                raise ValueError(
                    f"Failed to parse HTML file {file_path}: {html_err}"
                ) from html_err

        elif file_type == "xml":
            try:
                tree = ET.parse(file_path)
                root = tree.getroot()
                markdown_content = xml_to_markdown(root)
                title_elem = root.find(".//title")
                extracted_title = (
                    title_elem.text.strip()
                    if title_elem is not None and title_elem.text
                    else None
                )
                raw_metadata = {"xml_root_tag": root.tag}
            except ET.ParseError as xml_err:
                raise ValueError(
                    f"Failed to parse XML file {file_path}: {xml_err}"
                ) from xml_err

        elif file_type == "opml":
            try:
                tree = ET.parse(file_path)
                root = tree.getroot()
                markdown_content = opml_to_markdown(root)
                title_elem = root.find("./head/title")
                extracted_title = (
                    title_elem.text.strip()
                    if title_elem is not None and title_elem.text
                    else None
                )
                raw_metadata = {"opml_title": extracted_title}
            except ET.ParseError as opml_err:
                raise ValueError(
                    f"Failed to parse OPML file {file_path}: {opml_err}"
                ) from opml_err

        elif file_type == "text":
            try:
                with open(file_path, "r", encoding="utf-8") as file:
                    markdown_content = file.read()
                epub_title, epub_author = extract_epub_metadata_from_text(
                    markdown_content
                )
                extracted_title = epub_title
                if epub_author:
                    extracted_author = epub_author
                raw_metadata = {
                    "maybe_epub_title": epub_title,
                    "maybe_epub_author": epub_author,
                }
            except Exception as text_err:
                raise ValueError(
                    f"Failed to read text file {file_path}: {text_err}"
                ) from text_err
        else:
            raise ValueError(f"Unsupported file type for processing: {file_type}")

        if markdown_content:  # Check if None before regex
            markdown_content = re.sub(r"\n{3,}", "\n\n", markdown_content).strip()
        if not markdown_content:  # Check after potential stripping
            raise ValueError(
                f"Content extraction failed or resulted in empty content for {file_path}."
            )
        result["content"] = markdown_content

        # Finalize metadata
        final_title = title_override or extracted_title or filename_stem
        final_author = author_override or extracted_author
        result["metadata"] = {
            "title": final_title,
            "author": final_author,
            "source_filename": file_path_obj.name,
            "raw": raw_metadata,
        }
        final_title_for_logger = (
            final_title  # Update for accurate logger if processing was successful
        )
        logger.debug(
            f"Final metadata - Title: {final_title_for_logger}, Author: {final_author}"
        )

        # 2. Chunking
        processed_chunks = None
        if perform_chunking:
            effective_chunk_options = chunk_options or {}
            # Default method for general documents
            effective_chunk_options.setdefault("method", "recursive")
            # Set default size/overlap if not provided
            effective_chunk_options.setdefault("max_size", 1000)
            effective_chunk_options.setdefault("overlap", 200)

            logger.info(
                f"Chunking {file_type} content with options: {effective_chunk_options}"
            )
            try:
                # Lazy import to avoid circular dependency
                from ..RAG_Search.chunking_service import improved_chunking_process

                # Use a more generic chunking function
                processed_chunks = improved_chunking_process(
                    markdown_content, effective_chunk_options
                )

                if not processed_chunks:
                    logger.warning(
                        f"Chunking produced no chunks for {file_path}. Using full text as one chunk."
                    )
                    processed_chunks = [
                        {"text": markdown_content, "metadata": {"chunk_num": 0}}
                    ]
                    result["warnings"].append(
                        "Chunking yielded no results; using full text."
                    )
                else:
                    logger.info(f"Total chunks created: {len(processed_chunks)}")
                    log_histogram(
                        f"{file_type}_chunks_created",
                        len(processed_chunks),
                        labels={"file_path": file_path},
                    )

                result["chunks"] = processed_chunks

            except Exception as chunk_err:
                logger.opt(exception=True).error(
                    f"Chunking failed for {file_path}: {chunk_err}"
                )
                result["warnings"].append(f"Chunking failed: {chunk_err}")
                processed_chunks = [
                    {
                        "text": markdown_content,
                        "metadata": {
                            "chunk_num": 0,
                            "error": f"Chunking failed: {chunk_err}",
                        },
                    }
                ]
                result["chunks"] = processed_chunks  # Store fallback chunk
        else:
            processed_chunks = [
                {"text": markdown_content, "metadata": {"chunk_num": 0}}
            ]
            result["chunks"] = processed_chunks
            logger.info("Chunking disabled. Using full text as one chunk.")

        # 3. Summarization / Analysis
        final_analysis = None
        # `processed_chunks` is guaranteed to be non-empty list here if markdown_content was valid.
        # (task-3301, amended by the xhigh review round / F8) A credential
        # or the Library seam's explicit keyless opt-in -- see the epub
        # path's note.
        from .analysis_gate import analysis_credentials_ok

        if (
            perform_analysis
            and api_name
            and analysis_credentials_ok(api_key, keyless_ok)
        ):
            from ..LLM_Calls.Summarization_General_Lib import analyze

            logger.info(
                f"Summarization enabled for {len(processed_chunks)} chunks of {file_type}."
            )
            log_counter(
                f"{file_type}_summarization_attempt",
                value=len(processed_chunks),
                labels={"file_path": file_path, "api_name": api_name},
            )
            chunk_summaries = []
            summarized_chunks_for_result = []

            # --- B14: bounded-concurrency per-chunk analysis ---
            # Same shape as the EPUB loop above: LLM calls fan out under a
            # small thread pool; assembly below is serial and in chunk order
            # so results/warnings match the historical serial loop exactly.
            from .analysis_concurrency import analyze_chunks_concurrently

            _plain_chunk_texts = [chunk.get("text", "") for chunk in processed_chunks]
            _batch_error_pairs: List[Any] = []  # (marker id, exception), worker-thread appends
            _batch_error_lock = threading.Lock()

            def _analyze_chunk(text: str) -> str:
                # Mirrors the serial loop's per-chunk isolation: a failing
                # chunk becomes the same ``[Summarization Error: ...]``
                # marker instead of aborting the batch. The assembly step
                # recovers the exact exception (for the warning text) via the
                # marker's object identity, so a genuine analysis can never be
                # mistaken for an error slot.
                try:
                    return analyze(
                        api_name=api_name,
                        input_data=text,
                        custom_prompt_arg=custom_prompt,
                        api_key=api_key,
                        system_message=system_prompt,
                        streaming=False,
                    )
                except Exception as summ_err:
                    marker = f"[Summarization Error: {summ_err}]"
                    with _batch_error_lock:
                        _batch_error_pairs.append((id(marker), summ_err))
                    return marker

            # Indices of chunks with text (empty chunks are never analyzed).
            _nonempty_indices = [i for i, t in enumerate(_plain_chunk_texts) if t]
            _analyses: Dict[int, Any] = {}
            if _nonempty_indices:
                _nonempty_results = analyze_chunks_concurrently(
                    [_plain_chunk_texts[i] for i in _nonempty_indices],
                    _analyze_chunk,
                )
                _analyses = dict(zip(_nonempty_indices, _nonempty_results))
            _error_exc_by_marker_id = dict(_batch_error_pairs)

            # Serial assembly in chunk order (warnings/summaries keep the
            # exact order the serial loop produced).
            for i, chunk in enumerate(processed_chunks):
                chunk_text = _plain_chunk_texts[i]
                chunk_metadata = chunk.get("metadata", {})
                analysis_text = _analyses.get(i) if chunk_text else None
                if chunk_text:
                    summ_err = (
                        _error_exc_by_marker_id.get(id(analysis_text))
                        if analysis_text is not None
                        else None
                    )
                    if summ_err is not None:
                        logger.warning(
                            f"Summarization failed for chunk {i} of {file_path}: {summ_err}"
                        )
                        chunk_metadata["summary"] = analysis_text
                        result["warnings"].append(
                            f"Summarization failed for chunk {i}: {summ_err}"
                        )
                    elif analysis_text and analysis_text.strip():
                        chunk_summaries.append(analysis_text)
                        chunk_metadata["summary"] = analysis_text
                    else:
                        chunk_metadata["summary"] = None
                        logger.debug(
                            f"Summarization yielded empty result for chunk {i} of {file_path}."
                        )

                chunk["metadata"] = chunk_metadata
                summarized_chunks_for_result.append(chunk)

            result["chunks"] = summarized_chunks_for_result

            if chunk_summaries:
                if summarize_recursively and len(chunk_summaries) > 1:
                    logger.info(
                        "Performing recursive summarization on chunk summaries."
                    )
                    try:
                        final_analysis = analyze(
                            api_name,
                            "\n\n---\n\n".join(chunk_summaries),
                            custom_prompt or "Provide an overall summary.",
                            api_key,
                            system_prompt,
                            None,
                            False,
                        )
                        if not final_analysis or not final_analysis.strip():
                            logger.warning(
                                f"Recursive summarization for {file_path} yielded empty result. Falling back."
                            )
                            final_analysis = "\n\n---\n\n".join(chunk_summaries)
                            result["warnings"].append(
                                "Recursive summarization yielded empty result."
                            )
                        else:
                            log_counter(
                                f"{file_type}_recursive_summarization_success",
                                labels={"file_path": file_path},
                            )
                    except Exception as rec_summ_err:
                        logger.error(
                            f"Recursive summarization failed for {file_path}: {rec_summ_err}"
                        )
                        final_analysis = (
                            f"[Recursive Summarization Error: {rec_summ_err}]\n\n"
                            + "\n\n---\n\n".join(chunk_summaries)
                        )
                        result["warnings"].append(
                            f"Recursive summarization failed: {rec_summ_err}"
                        )
                        log_counter(
                            f"{file_type}_recursive_summarization_error",
                            labels={"file_path": file_path, "error": str(rec_summ_err)},
                        )
                else:
                    final_analysis = "\n\n---\n\n".join(chunk_summaries)

            result["analysis"] = final_analysis
            log_counter(
                f"{file_type}_chunks_summarized",
                value=len(chunk_summaries),
                labels={"file_path": file_path},
            )
            logger.info("Summarization processing completed.")
        # Log summarization skipped reasons
        elif not perform_analysis:
            logger.info("Summarization disabled.")
        elif not api_name or not analysis_credentials_ok(
            api_key, keyless_ok
        ):  # This implies perform_analysis was true
            logger.warning("Summarization skipped: API name or key not provided.")
        # The case for `not processed_chunks` is unreachable here if content was extracted.
        # If `processed_chunks` was empty for some reason, summarization loop above handles it gracefully.

        # Final status determination
        if result["warnings"]:
            result["status"] = "Warning"
        else:
            result["status"] = "Success"
        # Removed redundant log_counter here; the one at the end covers all statuses.

    except FileNotFoundError:
        logger.error(f"{file_type.capitalize()} file not found: {file_path}")
        result["status"] = "Error"
        result["error"] = "File not found"
        log_counter(
            f"{file_type}_processing_error",
            labels={"file_path": file_path, "error": "FileNotFoundError"},
        )
    except ValueError as ve:
        logger.error(
            f"Processing value error for {file_type} file {file_path}: {str(ve)}"
        )
        result["status"] = "Error"
        result["error"] = str(ve)
        log_counter(
            f"{file_type}_processing_error",
            labels={"file_path": file_path, "error": "ValueError"},
        )
    except Exception as e:
        logger.exception(f"Error processing {file_type} file {file_path}: {str(e)}")
        result["status"] = "Error"
        result["error"] = str(e)
        log_counter(
            f"{file_type}_processing_error",
            labels={"file_path": file_path, "error": type(e).__name__},
        )

    end_time = datetime.now()
    processing_time = (end_time - start_time).total_seconds()
    log_histogram(
        f"{file_type}_processing_duration",
        processing_time,
        labels={"file_path": file_path},
    )
    # Use final_title_for_logger which is guaranteed to be defined
    logger.info(
        f"{file_type.capitalize()} file '{final_title_for_logger}' processed with status: {result['status']}."
    )
    # This log_counter correctly reflects the final status (Success, Warning, or Error)
    log_counter(
        f"{file_type}_processing_{result['status'].lower()}",
        labels={"file_path": file_path},
    )

    if not result[
        "warnings"
    ]:  # Convert empty list to None for cleaner output if desired
        result["warnings"] = None
    return result


def extract_epub_metadata(content: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Extracts Title and Author from a string based on "Title:" and "Author:" prefixes.

    Searches for lines starting with "Title:" and "Author:" (case-sensitive,
    expects newline after value) and extracts the subsequent text.

    Args:
        content (str): The text content to search within.

    Returns:
        Tuple[Optional[str], Optional[str]]: A tuple containing the extracted
        title (or None if not found) and author (or None if not found).
    """
    title_match = re.search(r"Title:\s*(.*?)\n", content)
    author_match = re.search(r"Author:\s*(.*?)\n", content)

    title = title_match.group(1) if title_match else None
    author = author_match.group(1) if author_match else None

    return title, author


def ingest_text_file(file_path, title=None, author=None, keywords=None, db=None):
    """
    Ingests a plain text file into the database with optional metadata.

    This function reads a text file, attempts to determine its title and author
    (using provided values, extracting from content if 'epub_converted' keyword
    is present, or defaulting to filename/Unknown), and then adds it to a
    database using `add_media_with_keywords`.

    **Note:** This function directly interacts with a database.

    Args:
        file_path (str): Path to the text file.
        title (Optional[str], optional): Title of the document. If None, the function
            attempts to extract it (if 'epub_converted' in keywords) or uses the
            filename (without extension). Defaults to None.
        author (Optional[str], optional): Author of the document. If None, the function
            attempts to extract it (if 'epub_converted' in keywords) or defaults to
            'Unknown'. Defaults to None.
        keywords (Optional[str], optional): A comma-separated string of keywords.
            If None, defaults to 'text_file,epub_converted'.
            'text_file' and 'epub_converted' are always added if keywords are provided.
            Defaults to None.
        db (Optional[MediaDatabase]): Database instance. Required for ingestion.

    Returns:
        - str: Status message indicating success or failure.
    """
    if db is None:
        raise TypeError("A MediaDatabase instance is required to ingest text files")

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            content = file.read()

        # Check if it's a converted epub and extract metadata if so
        if "epub_converted" in (keywords or "").lower():
            extracted_title, extracted_author = extract_epub_metadata(content)
            title = title or extracted_title
            author = author or extracted_author
            logger.debug(
                f"Extracted metadata for converted EPUB - Title: {title}, Author: {author}"
            )

        # If title is still not provided, use the filename without extension
        if not title:
            title = os.path.splitext(os.path.basename(file_path))[0]

        # If author is still not provided, set it to 'Unknown'
        if not author:
            author = "Unknown"

        # If keywords are not provided, use a default keyword
        if not keywords:
            keywords = "text_file,epub_converted"
        else:
            keywords = f"text_file,epub_converted,{keywords}"

        # Add the text file to the database
        db.add_media_with_keywords(
            url="its_a_book",
            title=title,
            media_type="book",
            content=content,
            keywords=keywords,
            prompt="No prompt for text files",
            summary="No summary for text files",
            transcription_model="None",
            author=author,
            ingestion_date=datetime.now().strftime("%Y-%m-%d"),
        )

        logger.info(f"Text file '{title}' by {author} ingested successfully.")
        return f"Text file '{title}' by {author} ingested successfully."
    except Exception as e:
        logger.error(f"Error ingesting text file: {str(e)}")
        return f"Error ingesting text file: {str(e)}"


def ingest_folder(folder_path, keywords=None, db=None):
    """
    Ingests all text files (.txt) within a specified folder into the database.

    Iterates through all files in the given `folder_path`. For each file ending
    with '.txt' (case-insensitive), it calls `ingest_text_file` to process and
    add it to the database.

    **Note:** This function directly interacts with a database via `ingest_text_file`.

    Args:
        folder_path (str): Path to the folder containing text files.
        keywords (Optional[str], optional): A comma-separated string of keywords
            to be added to each text file ingested from this folder. These keywords
            are passed to `ingest_text_file`. Defaults to None.
        db (Optional[MediaDatabase]): Database instance passed to `ingest_text_file`.

    Returns:
        str: A string containing combined status messages from each `ingest_text_file`
             call, separated by newlines. If an error occurs while accessing or
             listing the folder, an error message for the folder operation is returned.
    """
    results = []
    try:
        logger.info(f"Ingesting all text files from folder {folder_path}")
        for filename in os.listdir(folder_path):
            if filename.lower().endswith(".txt"):
                file_path = os.path.join(folder_path, filename)
                result = ingest_text_file(file_path, keywords=keywords, db=db)
                results.append(result)
        logger.info("Completed ingestion of all text files in the folder.")
    except Exception as e:
        logger.exception(f"Error ingesting folder: {str(e)}")
        return f"Error ingesting folder: {str(e)}"

    return "\n".join(results)


def process_mobi(
    file_path: str,
    title_override: Optional[str] = None,
    author_override: Optional[str] = None,
    keywords: Optional[List[str]] = None,
    custom_prompt: Optional[str] = None,
    system_prompt: Optional[str] = None,
    perform_chunking: bool = True,
    chunk_options: Optional[Dict[str, Any]] = None,
    perform_analysis: bool = False,
    api_name: Optional[str] = None,
    api_key: Optional[str] = None,
    keyless_ok: bool = False,
    summarize_recursively: bool = False,
) -> Dict[str, Any]:
    """
    Process MOBI/AZW/AZW3 ebook files.

    This function attempts to use the mobi library if available, otherwise
    falls back to converting to a temporary format or extracting raw text.
    """
    datetime.now()
    result: Dict[str, Any] = {
        "status": "Pending",
        "input_ref": file_path,
        "processing_source": file_path,
        "media_type": "ebook",
        "content": None,
        "metadata": {"title": None, "author": None, "raw": None},
        "chunks": None,
        "analysis": None,
        "keywords": keywords or [],
        "error": None,
        "warnings": [],
        "analysis_details": {
            "analysis_model": api_name if perform_analysis else None,
            "custom_prompt_used": custom_prompt if perform_analysis else None,
            "system_prompt_used": system_prompt if perform_analysis else None,
            "summarized_recursively": summarize_recursively
            if perform_analysis
            else False,
        },
    }

    try:
        # Try to import mobi library
        mobi = get_safe_import("mobi", "mobi")

        if mobi:
            # Use mobi library to extract content
            logger.info(f"Using mobi library to process {file_path}")
            # Implementation would go here if mobi library is available
            # For now, we'll fallback to basic extraction
            raise ImportError("Full mobi support not yet implemented")
        else:
            raise ImportError("mobi library not available")

    except ImportError:
        # Fallback: Try to extract text using basic methods
        logger.warning(
            f"mobi library not available, attempting basic text extraction for {file_path}"
        )
        result["warnings"].append(
            "Using basic text extraction for MOBI file (install 'mobi' for better support)"
        )

        try:
            # The fallback below reads the whole file and then walks it one
            # byte at a time in Python, so an unbounded read here is the
            # expensive kind. Same cap the plaintext/HTML ingest path uses.
            from .local_file_ingestion import read_ingest_file_bytes

            binary_content = read_ingest_file_bytes(file_path)

            # Simple text extraction - look for readable ASCII/UTF-8 sequences
            # This is a very basic approach and won't preserve formatting
            text_content = []
            current_text = []

            for byte in binary_content:
                if 32 <= byte <= 126 or byte in [
                    9,
                    10,
                    13,
                ]:  # Printable ASCII + tab/newline
                    current_text.append(chr(byte))
                else:
                    if (
                        len(current_text) > 20
                    ):  # Only keep sequences longer than 20 chars
                        text_content.append("".join(current_text))
                    current_text = []

            # Join extracted text
            extracted_text = "\n".join(text_content)

            if len(extracted_text) < 100:
                raise ValueError("Could not extract meaningful text from MOBI file")

            result["content"] = extracted_text

            # Try to extract title from filename
            file_path_obj = Path(file_path)
            final_title = title_override or file_path_obj.stem
            final_author = author_override or "Unknown"

            result["metadata"] = {
                "title": final_title,
                "author": final_author,
                "source_filename": file_path_obj.name,
                "format": file_path_obj.suffix,
            }

            # Continue with chunking and analysis using the same logic as process_epub
            processed_chunks = None
            if perform_chunking:
                effective_chunk_options = chunk_options or {}
                # (task-3301 xhigh review round 2, F2) "recursive" is a
                # method NO chunker in this repo dispatches -- it always
                # raised and degraded to one full-text chunk. "sentences"
                # is the pre-branch Library default for every group; 500
                # mirrors process_pdf's sentences default (the old 1500
                # exceeds the sentence chunker's 1000-unit cap).
                effective_chunk_options.setdefault("method", "sentences")
                effective_chunk_options.setdefault("max_size", 500)
                effective_chunk_options.setdefault("overlap", 200)

                try:
                    # Lazy import to avoid circular dependency.
                    # (F2) Chunk_Lib's variant -- the one this call's
                    # ``chunk_options_dict`` kwarg belongs to; see the
                    # matching comment in process_epub.
                    from ..Chunking.Chunk_Lib import improved_chunking_process

                    processed_chunks = improved_chunking_process(
                        text=extracted_text, chunk_options_dict=effective_chunk_options
                    )
                    result["chunks"] = processed_chunks
                except Exception as e:
                    logger.error(f"Chunking failed for MOBI: {e}")
                    result["warnings"].append(f"Chunking failed: {str(e)}")
                    processed_chunks = [
                        {"text": extracted_text, "metadata": {"chunk_index": 1}}
                    ]
                    result["chunks"] = processed_chunks
            else:
                processed_chunks = [
                    {"text": extracted_text, "metadata": {"chunk_index": 1}}
                ]
                result["chunks"] = processed_chunks

            # Perform analysis if requested
            # (task-3301, amended by the xhigh review round / F8) A
            # credential or the Library seam's explicit keyless opt-in --
            # see the epub path's note.
            from .analysis_gate import analysis_credentials_ok

            if (
                perform_analysis
                and api_name
                and analysis_credentials_ok(api_key, keyless_ok)
                and processed_chunks
            ):
                # Similar analysis logic as in process_epub
                # Simplified for brevity
                result["analysis"] = "Analysis not implemented for MOBI yet"

            result["status"] = "Warning" if result["warnings"] else "Success"

        except Exception as e:
            logger.error(f"Failed to process MOBI file {file_path}: {e}")
            result["status"] = "Error"
            result["error"] = str(e)

    return result


def process_fb2(
    file_path: str,
    title_override: Optional[str] = None,
    author_override: Optional[str] = None,
    keywords: Optional[List[str]] = None,
    custom_prompt: Optional[str] = None,
    system_prompt: Optional[str] = None,
    perform_chunking: bool = True,
    chunk_options: Optional[Dict[str, Any]] = None,
    perform_analysis: bool = False,
    api_name: Optional[str] = None,
    api_key: Optional[str] = None,
    keyless_ok: bool = False,
    summarize_recursively: bool = False,
) -> Dict[str, Any]:
    """
    Process FB2 (FictionBook 2) ebook files.

    FB2 is an XML-based ebook format, so we can parse it using XML tools.
    """
    datetime.now()
    result: Dict[str, Any] = {
        "status": "Pending",
        "input_ref": file_path,
        "processing_source": file_path,
        "media_type": "ebook",
        "content": None,
        "metadata": {"title": None, "author": None, "raw": None},
        "chunks": None,
        "analysis": None,
        "keywords": keywords or [],
        "error": None,
        "warnings": [],
        "analysis_details": {
            "analysis_model": api_name if perform_analysis else None,
            "custom_prompt_used": custom_prompt if perform_analysis else None,
            "system_prompt_used": system_prompt if perform_analysis else None,
            "summarized_recursively": summarize_recursively
            if perform_analysis
            else False,
        },
    }

    try:
        logger.info(f"Processing FB2 file: {file_path}")

        # Parse FB2 XML
        tree = ET.parse(file_path)
        root = tree.getroot()

        # Extract metadata
        title_info = root.find(
            ".//{http://www.gribuser.ru/xml/fictionbook/2.0}title-info"
        )
        if title_info is not None:
            # Extract title
            book_title = title_info.find(
                ".//{http://www.gribuser.ru/xml/fictionbook/2.0}book-title"
            )
            if book_title is not None and book_title.text:
                extracted_title = book_title.text.strip()
            else:
                extracted_title = None

            # Extract author
            author_elem = title_info.find(
                ".//{http://www.gribuser.ru/xml/fictionbook/2.0}author"
            )
            if author_elem is not None:
                first_name = author_elem.find(
                    ".//{http://www.gribuser.ru/xml/fictionbook/2.0}first-name"
                )
                last_name = author_elem.find(
                    ".//{http://www.gribuser.ru/xml/fictionbook/2.0}last-name"
                )
                author_parts = []
                if first_name is not None and first_name.text:
                    author_parts.append(first_name.text.strip())
                if last_name is not None and last_name.text:
                    author_parts.append(last_name.text.strip())
                extracted_author = " ".join(author_parts) if author_parts else None
            else:
                extracted_author = None
        else:
            extracted_title = None
            extracted_author = None

        # Extract body content
        bodies = root.findall(".//{http://www.gribuser.ru/xml/fictionbook/2.0}body")
        text_content = []

        for body in bodies:
            # Process sections
            sections = body.findall(
                ".//{http://www.gribuser.ru/xml/fictionbook/2.0}section"
            )
            for section in sections:
                # Extract section title if available
                section_title = section.find(
                    ".//{http://www.gribuser.ru/xml/fictionbook/2.0}title"
                )
                if section_title is not None:
                    title_text = " ".join(section_title.itertext()).strip()
                    if title_text:
                        text_content.append(f"\n\n# {title_text}\n\n")

                # Extract paragraphs
                paragraphs = section.findall(
                    ".//{http://www.gribuser.ru/xml/fictionbook/2.0}p"
                )
                for p in paragraphs:
                    p_text = " ".join(p.itertext()).strip()
                    if p_text:
                        text_content.append(p_text + "\n\n")

        extracted_text = "".join(text_content)

        if not extracted_text.strip():
            raise ValueError("No text content found in FB2 file")

        result["content"] = extracted_text

        # Set metadata
        file_path_obj = Path(file_path)
        final_title = title_override or extracted_title or file_path_obj.stem
        final_author = author_override or extracted_author or "Unknown"

        result["metadata"] = {
            "title": final_title,
            "author": final_author,
            "source_filename": file_path_obj.name,
            "format": "fb2",
        }

        # Continue with chunking and analysis
        processed_chunks = None
        if perform_chunking:
            effective_chunk_options = chunk_options or {}
            # (task-3301 xhigh review round 2, F2) "recursive" is dispatched
            # by no chunker in this repo; "sentences" is the pre-branch
            # Library default, 500 the in-cap size -- see the matching
            # comment in process_mobi.
            effective_chunk_options.setdefault("method", "sentences")
            effective_chunk_options.setdefault("max_size", 500)
            effective_chunk_options.setdefault("overlap", 200)

            try:
                # Lazy import to avoid circular dependency.
                # (F2) Chunk_Lib's variant -- the one this call's
                # ``chunk_options_dict`` kwarg belongs to; see the matching
                # comment in process_epub.
                from ..Chunking.Chunk_Lib import improved_chunking_process

                processed_chunks = improved_chunking_process(
                    text=extracted_text, chunk_options_dict=effective_chunk_options
                )
                result["chunks"] = processed_chunks
            except Exception as e:
                logger.error(f"Chunking failed for FB2: {e}")
                result["warnings"].append(f"Chunking failed: {str(e)}")
                processed_chunks = [
                    {"text": extracted_text, "metadata": {"chunk_index": 1}}
                ]
                result["chunks"] = processed_chunks
        else:
            processed_chunks = [
                {"text": extracted_text, "metadata": {"chunk_index": 1}}
            ]
            result["chunks"] = processed_chunks

        # Perform analysis if requested
        # (task-3301, amended by the xhigh review round / F8) A credential
        # or the Library seam's explicit keyless opt-in -- see the epub
        # path's note.
        from .analysis_gate import analysis_credentials_ok

        if (
            perform_analysis
            and api_name
            and analysis_credentials_ok(api_key, keyless_ok)
            and processed_chunks
        ):
            # Similar analysis logic as in process_epub
            # Simplified for brevity
            result["analysis"] = "Analysis not implemented for FB2 yet"

        result["status"] = "Success"

    except ET.ParseError as e:
        logger.error(f"Failed to parse FB2 XML file {file_path}: {e}")
        result["status"] = "Error"
        result["error"] = f"Invalid FB2 format: {str(e)}"
    except Exception as e:
        logger.error(f"Failed to process FB2 file {file_path}: {e}")
        result["status"] = "Error"
        result["error"] = str(e)

    return result


#
# End of Function Definitions
#######################################################################################################################
