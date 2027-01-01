# audiobook_generator.py
# Description: AudioBook and Podcast generation functionality for the TTS module
#
# Imports
import asyncio
import re
import wave
from collections.abc import Awaitable, Callable, Iterator
from io import BytesIO
from typing import List, Dict, Any, Optional, Tuple, Literal
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path
import tempfile
from loguru import logger

# Third-party imports
from pydantic import BaseModel, Field

# Local imports
from tldw_chatbook.TTS.audio_schemas import OpenAISpeechRequest
from tldw_chatbook.TTS import get_tts_service
from tldw_chatbook.TTS.legacy_bridge import openai_internal_model_id
from tldw_chatbook.TTS.audio_service import build_ffmetadata_document
from tldw_chatbook.TTS.audio_stitch import write_wav_segments
from tldw_chatbook.Utils.text import sanitize_filename

# Text processing is handled by AdvancedTextProcessor
from tldw_chatbook.TTS.text_processor_advanced import AdvancedTextProcessor
from ..Metrics.metrics_logger import log_counter, log_histogram

#######################################################################################################################
#
# Data Models

#: What the voice lists store for "Use Narrator Voice"; never sent as a voice.
NARRATOR = "narrator"


@dataclass
class Chapter:
    """Represents a book chapter"""

    number: int
    title: str
    content: str
    start_position: int
    end_position: int
    voice: Optional[str] = None
    narrator_notes: Optional[str] = None
    estimated_duration: Optional[float] = None
    audio_file: Optional[Path] = None


@dataclass
class Character:
    """Represents a character with assigned voice"""

    name: str
    voice: str
    description: Optional[str] = None
    voice_settings: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AudioBookMetadata:
    """Metadata for the audiobook"""

    title: str
    author: str
    narrator: str
    language: str = "en"
    genre: Optional[str] = None
    publication_date: Optional[str] = None
    copyright: Optional[str] = None
    description: Optional[str] = None
    cover_image: Optional[Path] = None
    isbn: Optional[str] = None
    total_duration: Optional[float] = None
    chapter_count: int = 0


class AudioBookRequest(BaseModel):
    """Request model for audiobook generation"""

    content: str
    title: str
    author: str = "Unknown"
    narrator_voice: str = "alloy"
    provider: str = "openai"
    model: str = "tts-1"
    output_format: Literal["m4b", "mp3", "wav", "opus", "aac", "flac", "pcm"] = "mp3"
    chapter_detection: bool = True
    reviewed_chapters: Optional[tuple[Chapter, ...]] = None
    multi_voice: bool = False
    character_voices: Optional[Dict[str, str]] = Field(default_factory=dict)
    voice_settings: Optional[Dict[str, Any]] = Field(default_factory=dict)
    background_music: Optional[Path] = None
    music_volume: float = 0.1
    chapter_pause_duration: float = 2.0
    paragraph_pause_duration: float = 0.5
    sentence_pause_duration: float = 0.3
    max_chunk_size: int = Field(default=4000, gt=0)
    enable_ssml: bool = False
    normalize_audio: bool = True
    target_db: float = -20.0

    def chapters_for_generation(self) -> list[Chapter]:
        """Return the reviewed sequence or resolve chapters from the current source."""
        if self.chapter_detection:
            if self.reviewed_chapters:
                return [replace(chapter) for chapter in self.reviewed_chapters]
            return ChapterDetector.detect_chapters(self.content)
        return [Chapter(1, self.title, self.content, 0, len(self.content.split("\n")))]


class AudioBookProgress(BaseModel):
    """Progress tracking for audiobook generation"""

    total_chapters: int = 0
    completed_chapters: int = 0
    current_chapter: Optional[str] = None
    total_characters: int = 0
    processed_characters: int = 0
    estimated_duration: float = 0.0
    actual_duration: float = 0.0
    start_time: Optional[datetime] = None
    estimated_completion: Optional[datetime] = None
    status: str = "idle"
    errors: List[str] = Field(default_factory=list)


#######################################################################################################################
#
# Chapter Detection


class ChapterDetector:
    """Detects and extracts chapters from text content"""

    # Common chapter patterns
    CHAPTER_PATTERNS = [
        r"^Chapter\s+(\d+)(?:\s*[:\-]\s*(.*))?$",  # Chapter 1: Title
        r"^CHAPTER\s+(\d+)(?:\s*[:\-]\s*(.*))?$",  # CHAPTER 1: Title
        r"^Ch\.?\s*(\d+)(?:\s*[:\-]\s*(.*))?$",  # Ch. 1: Title
        r"^(\d+)\.?\s+(.+)$",  # 1. Title
        r"^Part\s+(\d+)(?:\s*[:\-]\s*(.*))?$",  # Part 1: Title
        r"^Section\s+(\d+)(?:\s*[:\-]\s*(.*))?$",  # Section 1: Title
    ]

    # Roman numeral patterns
    ROMAN_PATTERNS = [
        r"^Chapter\s+([IVXLCDM]+)(?:\s*[:\-]\s*(.*))?$",
        r"^([IVXLCDM]+)\.?\s+(.+)$",
    ]

    @classmethod
    def detect_chapters(cls, content: str) -> List[Chapter]:
        """
        Detect chapters in the content.

        Args:
            content: Full text content

        Returns:
            List of detected chapters
        """
        lines = content.split("\n")
        chapters = []
        # Exactly ONE chapter is "open" at a time: either the most recent
        # titled heading (current_title is its title) or, before any heading
        # has been seen, the untitled preamble (current_title is None). A new
        # heading closes the open chapter with the body accumulated since it;
        # EOF closes the last one the same way. (Task-16850: the previous
        # shape appended an empty "placeholder" per heading AND the body as a
        # separate chapter, back-filling only the final placeholder — a
        # 13-header book came out as ~25 alternating empty/full rows.)
        current_title: Optional[str] = None
        current_chapter_content = []
        current_chapter_start = 0
        chapter_number = 0

        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                if current_chapter_content:
                    current_chapter_content.append("")
                continue

            # Check if line matches any chapter pattern
            chapter_match = cls._match_chapter_pattern(line)

            if chapter_match:
                chapter_text = "\n".join(current_chapter_content)
                if current_title is not None:
                    # Close the pending titled chapter with its own body. A
                    # bodiless heading (back-to-back headings) keeps its
                    # (empty) chapter: dropping it would silently eat a title
                    # the user pasted.
                    chapters.append(
                        Chapter(
                            number=chapter_number,
                            title=current_title,
                            content=chapter_text if chapter_text.strip() else "",
                            start_position=current_chapter_start,
                            end_position=i - 1,
                        )
                    )
                elif chapter_text.strip():
                    # Preamble text before the first heading keeps its
                    # historical shape: an untitled number=0 / "Chapter 0" row.
                    chapters.append(
                        Chapter(
                            number=chapter_number,
                            title=f"Chapter {chapter_number}",
                            content=chapter_text,
                            start_position=current_chapter_start,
                            end_position=i - 1,
                        )
                    )

                # Open the new chapter for this heading
                chapter_number += 1
                current_title = (
                    chapter_match.get("title") or f"Chapter {chapter_number}"
                )
                current_chapter_content = []
                current_chapter_start = i
            else:
                current_chapter_content.append(line)

        # Close the last open chapter at EOF
        chapter_text = "\n".join(current_chapter_content)
        if current_title is not None:
            chapters.append(
                Chapter(
                    number=chapter_number,
                    title=current_title,
                    content=chapter_text if chapter_text.strip() else "",
                    start_position=current_chapter_start,
                    end_position=len(lines) - 1,
                )
            )
        elif chapter_text.strip():
            # Headerless document: one chapter holding everything (historical
            # numbering from the old EOF branch: number=1 / "Chapter 1").
            chapters.append(
                Chapter(
                    number=chapter_number + 1,
                    title=f"Chapter {chapter_number + 1}",
                    content=chapter_text,
                    start_position=current_chapter_start,
                    end_position=len(lines) - 1,
                )
            )

        # If no chapters detected, treat entire content as one chapter
        if not chapters:
            chapters.append(
                Chapter(
                    number=1,
                    title="Full Content",
                    content=content,
                    start_position=0,
                    end_position=len(lines) - 1,
                )
            )

        logger.info(f"Detected {len(chapters)} chapters")
        return chapters

    @classmethod
    def _match_chapter_pattern(cls, line: str) -> Optional[Dict[str, str]]:
        """Match line against chapter patterns"""
        # Try numeric patterns
        for pattern in cls.CHAPTER_PATTERNS:
            match = re.match(pattern, line, re.IGNORECASE)
            if match:
                groups = match.groups()
                return {
                    "number": groups[0],
                    "title": groups[1]
                    if len(groups) > 1 and groups[1]
                    else f"Chapter {groups[0]}",
                }

        # Try Roman numeral patterns
        for pattern in cls.ROMAN_PATTERNS:
            match = re.match(pattern, line, re.IGNORECASE)
            if match:
                groups = match.groups()
                return {
                    "number": groups[0],
                    "title": groups[1]
                    if len(groups) > 1 and groups[1]
                    else f"Chapter {groups[0]}",
                }

        return None


#######################################################################################################################
#
# Character Detection and Voice Assignment


class CharacterDetector:
    """Detects characters and dialogue in text"""

    # Between a quote and its speaker. On the next line, `Bob said, "Yes."` names
    # the speaker of the quote that follows instead, unless a comma ends this one.
    _GAP = r'(?:(?<=,")\s+|[^\S\n]+|[^\S\n]*\n[^\S\n]*(?!\w+\s+\w+,?\s*"))'
    # The rest of a line that its speaker cuts in two: `"No," said Ann, "never."`
    _REST = r'(?:,\s+"[^"]+")?'
    # Words before a colon that label a quote and speak nothing: `Note: "..."`
    # ponytail: a fixed English list, any other label still counts as a speaker.
    _LABELS = (
        "captions?|caution|epigraph|examples?|hints?|important|notes?"
        "|quotes?|quotation|reminder|summary|tips?|titles?|warnings?"
    )
    # The speaker may precede or follow the quoted passage.
    DIALOGUE_PATTERNS = [
        rf'"[^"]+"\s+said\s+(?P<speaker>\w+){_REST}',
        rf'"[^"]+"{_GAP}(?P<speaker>\w+)\s+(?:said|replied){_REST}',
        r'(?P<speaker>\w+)\s+(?:said|replied),?\s*"[^"]+"',
        r'"[^"]+,"\s+(?P<speaker>\w+)\s+\w+ed',
        rf'\b(?!(?i:{_LABELS}):)(?P<speaker>\w+):\s+"[^"]+"',
    ]

    @classmethod
    def detect_characters(cls, content: str) -> List[str]:
        """Find attributed speakers in the source."""
        names = {
            match["speaker"]
            for pattern in cls.DIALOGUE_PATTERNS
            for match in re.finditer(pattern, content)
            if match["speaker"][0].isupper()
        }
        return sorted(names)

    @classmethod
    def assign_dialogue_voices(
        cls, content: str, character_voices: Dict[str, str], narrator_voice: str
    ) -> List[Tuple[str, str]]:
        """
        Split content into segments with assigned voices.

        Args:
            content: Text content
            character_voices: Mapping of character names to voices
            narrator_voice: Default narrator voice

        Returns:
            List of (text, voice) tuples
        """
        segments = []
        last_end = 0

        # Find all dialogue sections
        dialogue_sections = []
        for pattern in cls.DIALOGUE_PATTERNS:
            matches = re.finditer(pattern, content)
            for match in matches:
                if match["speaker"] not in character_voices:
                    continue  # The narrator reads it, unless it names another speaker.
                dialogue_sections.append(
                    {
                        "start": match.start(),
                        "end": match.end(),
                        "text": match.group(0),
                        "character": match["speaker"],
                    }
                )

        # Sort by position
        dialogue_sections.sort(key=lambda section: (section["start"], -section["end"]))

        # Create segments
        for section in dialogue_sections:
            if section["start"] < last_end:
                continue  # Another attribution pattern already consumed this quote.
            # Add narrator text before dialogue
            if section["start"] > last_end:
                narrator_text = content[last_end : section["start"]].strip()
                if narrator_text:
                    segments.append((narrator_text, narrator_voice))

            # Add dialogue with character voice
            segments.append((section["text"], character_voices[section["character"]]))

            last_end = section["end"]

        # Add remaining narrator text
        if last_end < len(content):
            narrator_text = content[last_end:].strip()
            if narrator_text:
                segments.append((narrator_text, narrator_voice))

        return segments


#######################################################################################################################
#
# AudioBook Generator


async def _run_audio_work(function, /, *args, **kwargs):
    """Drain native work before its private staging directory can be removed."""
    worker = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not worker.cancelled():
            worker.exception()
        raise


class AudioBookGenerator:
    """Main audiobook generation engine"""

    def __init__(self, tts_service=None):
        self.tts_service = tts_service
        self.text_processor = AdvancedTextProcessor()
        self.progress = AudioBookProgress()
        self._generation_task = None

    async def initialize(self):
        """Initialize the generator with TTS service"""
        if not self.tts_service:
            self.tts_service = await get_tts_service()

    async def generate_audiobook(
        self,
        request: AudioBookRequest,
        progress_callback: Optional[
            Callable[[AudioBookProgress], Awaitable[None]]
        ] = None,
    ) -> Path:
        """
        Generate a complete audiobook.

        Args:
            request: AudioBook generation request
            progress_callback: Optional callback for progress updates

        Returns:
            Path to the generated audiobook file
        """
        if self._generation_task is not None:
            raise RuntimeError("An audiobook is already being generated")
        self._generation_task = asyncio.current_task()
        self.progress = AudioBookProgress(
            status="initializing", start_time=datetime.now()
        )
        output_path = None
        completed = False
        try:
            with tempfile.TemporaryDirectory(prefix="audiobook-") as directory:
                staging = Path(directory) / f"book.{request.output_format}"
                await self._render_book(request, progress_callback, staging)
                name = sanitize_filename(f"{request.title} - {request.author}")
                name = "".join(char for char in name if char.isprintable())
                # Keep a unique name even across concurrent books with the same title.
                prefix = name.encode("utf-8")[:150].decode("utf-8", errors="ignore")
                with tempfile.NamedTemporaryFile(
                    prefix=f"{prefix}_", suffix=staging.suffix, delete=False
                ) as reserved:
                    output_path = Path(reserved.name)
                staging.replace(output_path)
            self.progress.status = "completed"
            if progress_callback:
                await progress_callback(self.progress)
            completed = True
            return output_path
        except asyncio.CancelledError:
            self.progress.status = "cancelled"
            raise
        except Exception as error:
            self.progress.status = "failed"
            self.progress.errors.append(str(error))
            if progress_callback:
                await progress_callback(self.progress)
            logger.error("Audiobook generation failed ({})", type(error).__name__)
            raise
        finally:
            if output_path is not None and not completed:
                output_path.unlink(missing_ok=True)
            self._generation_task = None

    async def _render_book(self, request, progress_callback, output_path: Path) -> None:
        """Synthesize and assemble the book inside its private staging directory."""
        chapters = request.chapters_for_generation()

        characters = []
        if request.multi_voice:
            for name in CharacterDetector.detect_characters(
                "\n".join(chapter.content for chapter in chapters)
            ):
                voice = (request.character_voices or {}).get(name)
                if not voice or voice == NARRATOR:
                    voice = request.narrator_voice
                characters.append(Character(name=name, voice=voice))
        self.progress.total_characters = len(characters)
        self.progress.total_chapters = len(chapters)
        total_words = sum(len(chapter.content.split()) for chapter in chapters)
        self.progress.estimated_duration = total_words * 60 / 150
        self.progress.estimated_completion = datetime.now() + timedelta(
            seconds=self.progress.estimated_duration
        )
        files = []
        for index, chapter in enumerate(chapters, start=1):
            self.progress.current_chapter = chapter.title
            self.progress.status = f"generating_chapter_{index}"
            if progress_callback:
                await progress_callback(self.progress)
            path = output_path.parent / f"chapter-{index}.wav"
            await self._generate_chapter_audio(chapter, request, characters, path)
            files.append(path)
            self.progress.completed_chapters += 1
            with wave.open(str(path), "rb") as reader:
                self.progress.actual_duration += (
                    reader.getnframes() / reader.getframerate()
                )

        self.progress.status = "combining_chapters"
        if progress_callback:
            await progress_callback(self.progress)
        wav = (
            output_path
            if request.output_format == "wav"
            else output_path.with_suffix(".wav")
        )
        times = await _run_audio_work(
            write_wav_segments,
            files,
            wav,
            gap_ms=round(request.chapter_pause_duration * 1000),
        )
        if request.output_format == "wav":
            return

        metadata_path = None
        if request.output_format == "m4b":
            self.progress.status = "adding_metadata"
            if progress_callback:
                await progress_callback(self.progress)
            metadata_path = output_path.with_suffix(".ffmeta")
            document = build_ffmetadata_document(
                {
                    "title": request.title,
                    "artist": request.narrator_voice,
                    "album_artist": request.author,
                    "album": request.title,
                    "genre": "Audiobook",
                },
                [chapter.title for chapter in chapters],
                times,
                times[-1],
            )
            metadata_path.write_text(document, encoding="utf-8", newline="\n")
        await self._encode_book(wav, output_path, metadata_path)

    @staticmethod
    async def _encode_book(wav: Path, output: Path, metadata: Path | None) -> None:
        """Encode once from the assembled WAV and await encoder teardown on cancellation."""
        args = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(wav)]
        if metadata is not None:
            args += [
                "-f",
                "ffmetadata",
                "-i",
                str(metadata),
                "-map_metadata",
                "1",
                "-map_chapters",
                "1",
            ]
        args += ["-map", "0:a:0"]
        container_options = {
            ".m4b": ["-c:a", "aac", "-b:a", "128k", "-f", "mp4"],
            ".aac": ["-c:a", "aac", "-f", "adts"],
            ".pcm": ["-ar", "24000", "-ac", "1", "-f", "s16le"],
        }
        args += container_options.get(output.suffix, []) + [str(output)]
        try:
            process = await asyncio.create_subprocess_exec(
                *args,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"Install ffmpeg to export {output.suffix[1:].upper()} audiobooks"
            ) from exc
        try:
            _, diagnostic = await asyncio.wait_for(process.communicate(), timeout=3600)
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()
        if process.returncode:
            message = diagnostic.decode(errors="replace").strip()
            raise RuntimeError(
                f"Audiobook encoder failed ({process.returncode}): {message[:500]}"
            )

    @staticmethod
    def _join_wav(parts: list[bytes], pause: float) -> bytes:
        if len(parts) == 1:
            return parts[0]
        destination = BytesIO()
        write_wav_segments(parts, destination, gap_ms=round(pause * 1000))
        return destination.getvalue()

    def _provider_inputs(self, text: str, request: AudioBookRequest) -> Iterator[str]:
        """Bound the final provider payload and preserve complete SSML documents."""
        limit = request.max_chunk_size
        processed = self.text_processor.format_for_tts(text, request.provider)
        if len(processed) <= limit:
            yield processed
            return
        if request.provider == "elevenlabs":
            # This formatter emits complete SSML. Split the source and format
            # each part separately so a request never contains a cut XML tag.
            if len(text) < 2:
                raise ValueError(
                    "Chunk size is too small for the provider's SSML markup"
                )
            middle = len(text) // 2
            boundary = text.rfind(" ", 1, middle + 1)
            cut = boundary + 1 if boundary > 0 else middle
            for half in (text[:cut], text[cut:]):
                if half.strip():
                    yield from self._provider_inputs(half, request)
            return
        start = 0
        while len(processed) - start > limit:
            end = start + limit
            boundary = processed.rfind(" ", start + 1, end)
            if boundary >= 0:
                end = boundary + 1
            yield processed[start:end]
            start = end
        if start < len(processed):
            yield processed[start:]

    async def _generate_chapter_audio(
        self,
        chapter: Chapter,
        request: AudioBookRequest,
        characters: List[Character],
        path: Path,
    ) -> None:
        """Synthesize each voice once per bounded input, then join PCM with the configured pauses."""
        if request.multi_voice and characters:
            segments = CharacterDetector.assign_dialogue_voices(
                chapter.content,
                {c.name: c.voice for c in characters},
                request.narrator_voice,
            )
        else:
            segments = [(chapter.content, request.narrator_voice)]
        voices = []
        model_id = self._get_internal_model_id(request.provider, request.model)
        for text, voice in segments:
            if not text.strip():
                continue
            slices = []
            for payload in self._provider_inputs(text, request):
                speech = OpenAISpeechRequest(
                    model=request.model,
                    input=payload,
                    voice=voice,
                    response_format="wav",
                    stream=False,
                )
                audio = bytearray()
                async for chunk in self.tts_service.generate_audio_stream(
                    speech, model_id
                ):
                    audio.extend(chunk)
                slices.append(bytes(audio))
                log_counter(
                    "tts_generation_total",
                    labels={
                        "provider": request.provider,
                        "model": request.model,
                        "voice": voice,
                        "format": "wav",
                    },
                )
                log_histogram(
                    "tts_character_count",
                    len(payload),
                    labels={"provider": request.provider, "model": request.model},
                )
            voices.append(await _run_audio_work(self._join_wav, slices, 0))
        if not voices:
            # Preserve a titled but empty chapter without sending empty text to TTS.
            with wave.open(str(path), "wb") as writer:
                writer.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            return
        await _run_audio_work(self._write_chapter, voices, path, request)

    def _write_chapter(
        self, voices: list[bytes], path: Path, request: AudioBookRequest
    ) -> None:
        audio = self._join_wav(voices, request.sentence_pause_duration)
        if request.normalize_audio:
            audio = self._normalize_audio(audio, "wav", request.target_db)
        path.write_bytes(audio)

    def _normalize_audio(
        self, audio_data: bytes, format: str, target_db: float
    ) -> bytes:
        """Normalize audio to target dB level"""
        try:
            from pydub import AudioSegment
            import io
            import numpy as np  # noqa: F401

            # Load audio from bytes
            audio = AudioSegment.from_file(io.BytesIO(audio_data), format=format)

            # Calculate current dBFS (decibels relative to full scale)
            current_db = audio.dBFS

            # If audio is silent or very quiet, skip normalization
            if current_db == -float("inf") or current_db < -60:
                logger.warning("Audio is too quiet to normalize effectively")
                return audio_data

            # Calculate gain adjustment needed
            gain_db = target_db - current_db

            # Apply gain (limit to reasonable range to prevent distortion)
            gain_db = max(-20, min(20, gain_db))  # Limit gain adjustment to ±20dB

            # Apply the gain
            normalized = audio.apply_gain(gain_db)

            # Export back to bytes
            buffer = io.BytesIO()
            normalized.export(buffer, format=format)
            return buffer.getvalue()

        except ImportError:
            logger.warning(
                "Audio normalization requires pydub and numpy. Install with: pip install pydub numpy"
            )
            return audio_data  # Return unchanged
        except Exception as e:
            # Its text can hold private paths.
            logger.error("Failed to normalize audio ({})", type(e).__name__)
            return audio_data  # Return unchanged on error

    def _get_internal_model_id(self, provider: str, model: str) -> str:
        """Map provider and model to internal model ID"""
        if provider == "openai":
            return openai_internal_model_id(model)
        elif provider == "elevenlabs":
            return f"elevenlabs_{model}"
        elif provider == "kokoro":
            return "local_kokoro_default_onnx"
        elif provider == "chatterbox":
            return "local_chatterbox_default"
        else:
            return model

    async def cancel_generation(self):
        """Cancel ongoing generation"""
        if self._generation_task:
            self._generation_task.cancel()

    def get_progress(self) -> AudioBookProgress:
        """Get current generation progress"""
        return self.progress


#
# End of audiobook_generator.py
#######################################################################################################################
