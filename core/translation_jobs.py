import logging
import shutil
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Lock
from typing import BinaryIO
from uuid import UUID

from filelock import FileLock
from filelock import Timeout as LockTimeout

from config.settings import Settings, language_label, normalize_source_language
from core.job_store import ACTIVE, JobStore, TranslationJob
from core.speech_recognition import recognize_speech
from core.translator import translate_with_gemini
from core.video_processor import prepare_video
from services.ffmpeg_service import FFmpegError
from services.gemini_service import GeminiError
from services.whisper_service import WhisperError
from utils.file_manager import load_project, new_project, save_project, stage_upload
from utils.validators import validate_video


logger = logging.getLogger(__name__)


class TranslationJobs:
    """One local worker with durable progress and translation checkpoints."""

    def __init__(self, output_dir: Path, temp_dir: Path) -> None:
        self.output_dir = output_dir
        self.media_dir = temp_dir / "translation-jobs"
        self.media_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        state_dir = output_dir / ".jobs"
        state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._process_lock = FileLock(state_dir / "worker.lock", thread_local=False)
        try:
            self._process_lock.acquire(timeout=0)
        except LockTimeout:
            raise RuntimeError("A translator server is already using this project's output folder.") from None
        try:
            self.store = JobStore(state_dir)
            self._recover()
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="movie-translator")
            self._future: Future | None = None
            self._submission_lock = Lock()
        except BaseException:
            self._process_lock.release()
            raise

    def close(self) -> None:
        self._executor.shutdown(wait=True)
        self._process_lock.release()

    def start(
        self, upload: BinaryIO, name: str, size: int, settings: Settings, *,
        source_language: str | None = None,
        max_bytes: int | None = None,
    ) -> str:
        self._require_key(settings)
        suffix = validate_video(name, size, max_bytes)
        requested_language = normalize_source_language(source_language)
        with self._submission_lock:
            self._require_idle()
            project = new_project(name, (), requested_language or "auto")
            self.store.create(project)
            folder = self.media_dir / project.id
            try:
                folder.mkdir(mode=0o700)
                path = folder / f"movie.{suffix}"
                stage_upload(upload, path, size, max_bytes)
                self._future = self._executor.submit(self._run, project.id, settings, path)
            except (ValueError, OSError, RuntimeError) as exc:
                self._cleanup(project.id)
                error = str(exc) if isinstance(exc, ValueError) else "Could not stage the upload. Check available disk space and folder permissions."
                self.store.update(project.id, "Failed", "validate", 0, error=error)
            return project.id

    def retry(self, identifier: str, settings: Settings) -> None:
        self._require_key(settings)
        with self._submission_lock:
            self._require_idle()
            job = self.store.get(identifier)
            if job is None or not job.can_retry:
                raise ValueError("This job has no transcript to retry. Upload the movie to start again.")
            self.store.update(identifier, "Queued", job.stage, job.progress, "Waiting to resume the saved translation")
            try:
                self._future = self._executor.submit(self._run, identifier, settings)
            except RuntimeError:
                self.store.update(identifier, "Failed", job.stage, job.progress, error="The worker is unavailable. Restart the app and retry.")

    def retranslate(self, identifier: str, settings: Settings) -> None:
        """Queue a fresh Khmer translation from the saved original dialogue, without re-transcribing the movie."""
        self._require_key(settings)
        with self._submission_lock:
            self._require_idle()
            try:
                project = load_project(identifier, self.output_dir)
            except (FileNotFoundError, ValueError, OSError):
                raise ValueError("Could not load this subtitle project. Reopen it and try again.") from None
            if not project.subtitles or any(not cue.source_text.strip() for cue in project.subtitles):
                raise ValueError("This project has no saved original dialogue. Import the movie again to translate it.")
            source_cues = tuple(
                replace(cue, text=cue.source_text, source_text=cue.source_text)
                for cue in project.subtitles
            )
            self.store.checkpoint(identifier, transcript=source_cues, translated=())
            self.store.update(identifier, "Queued", "translate", 0, "Waiting to re-translate the original dialogue")
            try:
                self._future = self._executor.submit(self._run, identifier, settings)
            except RuntimeError:
                self.store.update(identifier, "Failed", "translate", 0, error="The worker is unavailable. Restart the app and retry.")

    @staticmethod
    def _require_key(settings: Settings) -> None:
        if not settings.gemini_api_key:
            raise ValueError("Set GEMINI_API_KEY in the server environment or .env to start a translation.")

    def _require_idle(self) -> None:
        if self._future is not None and not self._future.done():
            raise ValueError("A movie is already processing. Wait for it to finish before starting another.")

    def _run(self, identifier: str, settings: Settings, movie: Path | None = None) -> None:
        def report(stage: str, portion: float, detail: str) -> None:
            self.store.update(identifier, "In progress", stage, portion, detail)

        try:
            job = self.store.get(identifier)
            requested_language = normalize_source_language(job.project.source_language)
            resolved_language = job.project.source_language or "auto"
            if movie is not None:
                try:
                    with prepare_video(movie, ffmpeg_binary=settings.ffmpeg_binary, work_root=movie.parent, report=report) as prepared:
                        report("speech", 0, "Faster-Whisper is loading the model and detecting dialogue")
                        speech_detail = (
                            f"Transcribing {language_label(requested_language)} dialogue"
                            if requested_language
                            else "Detecting language and transcribing dialogue"
                        )
                        transcript, detected_language = recognize_speech(
                            prepared.audio_path, settings, requested_language,
                            report=lambda portion: report("speech", portion, speech_detail),
                        )
                        if requested_language is not None and detected_language != requested_language:
                            raise WhisperError(
                                f"Choose a multilingual Whisper model for {language_label(requested_language)}, "
                                "such as small, medium, or large-v3."
                            )
                        resolved_language = normalize_source_language(detected_language) or requested_language or "auto"
                        self._preserve_source_video(identifier, movie)
                        self.store.checkpoint(identifier, transcript=transcript, source_language=resolved_language)
                finally:
                    self._cleanup(identifier)

            transcript, completed = self.store.read_checkpoint(identifier)
            if not transcript:
                raise ValueError("Whisper detected no speech. Try a video with clear dialogue.")
            if resolved_language == "km":
                completed = transcript
            elif len(completed) < len(transcript):
                report("translate", len(completed) / len(transcript), f"{len(completed):,} of {len(transcript):,} cues translated")
                completed = translate_with_gemini(
                    transcript, resolved_language, settings, self.output_dir / ".cache" / "translation",
                    lambda portion: report("translate", portion, f"{round(portion * len(transcript)):,} of {len(transcript):,} cues translated"),
                    completed=completed, checkpoint=lambda cues: self.store.checkpoint(identifier, translated=cues),
                )
            report("subtitles", 0, "Saving the timed subtitles and translation history")
            try:
                project = load_project(identifier, self.output_dir)
            except FileNotFoundError:
                project = job.project
            save_project(replace(project, subtitles=completed, source_language=resolved_language), self.output_dir)
            self.store.complete(identifier)
        except (FFmpegError, WhisperError, GeminiError, ValueError) as exc:
            self._fail(identifier, str(exc))
        except OSError:
            self._fail(identifier, "Could not read or save the translation. Check disk space and folder permissions.")
        except Exception as exc:
            logger.error("Translation job %s failed (%s)", identifier, type(exc).__name__)
            self._fail(identifier, "The translation could not finish. Check the server logs and try again.")

    def _fail(self, identifier: str, message: str) -> None:
        job = self.store.get(identifier)
        logger.warning("Translation job %s stopped at %s", identifier, job.stage)
        self.store.update(identifier, "Failed", job.stage, job.progress, error=message)

    def _preserve_source_video(self, identifier: str, movie: Path) -> None:
        if UUID(identifier).hex != identifier or not movie.is_file():
            return
        videos_dir = self.output_dir / "videos"
        videos_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        target = videos_dir / f"{identifier}{movie.suffix.lower()}"
        try:
            shutil.move(str(movie), str(target))
        except OSError:
            logger.warning("Could not preserve source video for job %s", identifier)

    def _cleanup(self, identifier: str) -> None:
        if UUID(identifier).hex != identifier:
            return
        path = self.media_dir / identifier
        if path.is_symlink():
            return
        try:
            shutil.rmtree(path)
        except FileNotFoundError:
            pass
        except OSError:
            logger.warning("Could not remove the private media directory for job %s", identifier)

    def _recover(self) -> None:
        # The process lock ensures these directories cannot belong to a running worker.
        for folder in self.media_dir.iterdir():
            if len(folder.name) == 32 and self.store.get(folder.name) is not None:
                self._cleanup(folder.name)
        for job in self.store.unfinished():
            identifier = job.project.id
            try:
                load_project(identifier, self.output_dir)
            except FileNotFoundError:
                if job.status in ACTIVE:
                    self.store.update(
                        identifier, "Failed", job.stage, job.progress,
                        error="The server stopped before this job finished.",
                    )
            else:
                self.store.complete(identifier)
