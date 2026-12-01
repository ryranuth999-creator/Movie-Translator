import json
import logging
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from threading import Event, Lock
from typing import BinaryIO
from uuid import UUID, uuid4

from filelock import FileLock, Timeout

from config.settings import OUTPUT_DIR, TEMP_DIR, Settings
from core.dub_store import DUB_ACTIVE, DUB_RESUMABLE, DubJob, DubStore
from core.video_dubber import DubbingStopped, dub_video
from models.subtitle_model import Subtitle
from services.ffmpeg_service import FFmpegError
from services.tts_service import TTSError, is_edge_voice
from utils.file_manager import stage_upload
from utils.validators import validate_video


logger = logging.getLogger(__name__)


class DubbingWorker:
    """Run one export at a time and persist its input and segment state on disk."""

    def __init__(self, output_dir: Path = OUTPUT_DIR, temp_dir: Path = TEMP_DIR) -> None:
        self.store = DubStore(output_dir / '.jobs')
        self.media_dir = temp_dir / 'dub-inputs'
        self.cache_dir = output_dir / '.cache' / 'tts'
        self.legacy_cache = temp_dir / 'tts-cache'
        self.media_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._process_lock = FileLock(self.store.path.with_suffix('.lock'), thread_local=False)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='khmer-dubber')
        self._lock = Lock()
        self._active_key: str | None = None
        self._stop = Event()
        self._requested = ''
        try:
            with self._process_lock.acquire(timeout=0):
                self._recover()
        except Timeout:
            pass

    def _recover(self) -> None:
        self.store.recover()
        with self.store.connect() as db:
            rows = db.execute("SELECT options FROM dub_jobs WHERE status NOT IN ('Completed', 'Cancelled')").fetchall()
        retained = {Path(json.loads(row['options'])['source']).parent for row in rows}
        for folder in self.media_dir.iterdir():
            try:
                is_job_folder = UUID(folder.name).hex == folder.name
            except ValueError:
                is_job_folder = False
            if not is_job_folder or not folder.is_dir() or folder.is_symlink():
                continue
            if folder.resolve() not in retained:
                self._cleanup(folder.resolve())
            else:
                for scratch in folder.glob('dub-*'):
                    if scratch.is_dir() and not scratch.is_symlink():
                        shutil.rmtree(scratch, ignore_errors=True)

    def close(self) -> None:
        self._executor.shutdown(wait=True)

    def get(self, key: str) -> DubJob | None:
        job = self.store.get(key)
        if job and job.status in DUB_ACTIVE:
            with self._lock:
                if self._active_key is None:
                    try:
                        with self._process_lock.acquire(timeout=0):
                            self._recover()
                            return self.store.get(key)
                    except Timeout:
                        pass
        return job

    def is_busy(self) -> bool:
        with self._lock:
            if self._active_key is not None:
                return True
            try:
                with self._process_lock.acquire(timeout=0):
                    return False
            except Timeout:
                return True

    def saved_options(self, key: str) -> dict | None:
        try:
            return json.loads(self.store.options(key))
        except ValueError:
            return None

    def _reserve(self, key: str) -> None:
        if self._active_key is not None:
            raise ValueError('Another Khmer-dubbed video is generating.')
        try:
            self._process_lock.acquire(timeout=0)
        except Timeout:
            raise ValueError('Another server is generating a Khmer-dubbed video.') from None
        self._active_key = key
        self._requested = ''
        self._stop.clear()

    def _release(self) -> None:
        self._active_key = None
        self._process_lock.release()

    def start(
        self, key: str, source: Path | BinaryIO, name: str, subtitles: tuple[Subtitle, ...],
        output_path: Path, settings: Settings, *, voice: str = 'auto',
        keep_background_audio: bool = True, background_volume: float = 0.18, voice_volume: float = 1.0,
        crop: tuple[float, float, float, float] | None = None,
        voice_overrides: dict[int, str] | None = None,
        swap_auto_gender: bool = False,
    ) -> None:
        if not subtitles:
            raise ValueError('There are no Khmer subtitles to dub.')
        uses_gemini = not is_edge_voice(voice) or any(not is_edge_voice(item) for item in (voice_overrides or {}).values())
        if uses_gemini and not settings.gemini_api_key:
            raise ValueError('Set GEMINI_API_KEY to use Gemini voices.')
        suffix = validate_video(name, None, None)
        folder = self.media_dir / uuid4().hex
        video = folder / f'source.{suffix}'
        options = {
            'source': str(video.resolve()), 'name': name, 'subtitles': [asdict(cue) for cue in subtitles],
            'model': settings.gemini_tts_model, 'uses_gemini': uses_gemini,
            'voice': voice, 'keep_background_audio': keep_background_audio,
            'background_volume': background_volume, 'voice_volume': voice_volume, 'crop': crop,
            'voice_overrides': voice_overrides or {},
            'swap_auto_gender': bool(swap_auto_gender),
        }
        with self._lock:
            self._reserve(key)
            created = False
            try:
                self._recover()
                previous = self.store.get(key)
                previous_media = Path(json.loads(self.store.options(key))['source']).parent if previous else None
                folder.mkdir(mode=0o700)
                if isinstance(source, Path):
                    try:
                        os.link(source.resolve(strict=True), video)
                    except OSError:
                        with source.open('rb') as handle:
                            stage_upload(handle, video, source.stat().st_size, None)
                else:
                    stage_upload(source, video, getattr(source, 'size', None), None)
                self.store.create(key, json.dumps(options, ensure_ascii=False), output_path.resolve())
                created = True
                if previous_media:
                    self._cleanup(previous_media)
                self._executor.submit(self._run, key, output_path.resolve(), settings, options)
            except BaseException:
                if created:
                    self.store.finish(key, 'Failed', 'Could not start dubbing', 'Restart the app to resume this job.')
                else:
                    shutil.rmtree(folder, ignore_errors=True)
                self._release()
                raise

    def resume(self, key: str, settings: Settings) -> None:
        with self._lock:
            self._reserve(key)
            try:
                self._recover()
                job = self.store.get(key)
                if job is None or job.status not in DUB_RESUMABLE:
                    raise ValueError('This dubbing job cannot be resumed.')
                options = json.loads(self.store.options(key))
                if not Path(options['source']).is_file():
                    raise ValueError('The saved source is missing. Select the movie and generate again.')
                if options['uses_gemini'] and not settings.gemini_api_key:
                    raise ValueError('Set GEMINI_API_KEY to resume this dubbing job.')
                self.store.finish(key, 'In progress', 'Checking saved audio')
                try:
                    self._executor.submit(self._run, key, job.output_path, settings, options)
                except RuntimeError:
                    self.store.finish(key, 'Failed', 'Could not start dubbing', 'Restart the app to resume this job.')
                    raise
            except BaseException:
                self._release()
                raise

    def control(self, key: str, *, cancel: bool = False) -> None:
        with self._lock:
            job = self.store.get(key)
            if job and key == self._active_key and job.status in DUB_ACTIVE:
                if self._requested != 'Cancelled':
                    self._requested = 'Cancelled' if cancel else 'Paused'
                    self.store.stopping(key, 'Cancelling' if cancel else 'Pausing')
                    self._stop.set()
                return
            if cancel and job and job.status in DUB_RESUMABLE:
                self._reserve(key)
                try:
                    options = json.loads(self.store.options(key))
                    self.store.finish(key, 'Cancelled', 'Cancelled')
                    self._cleanup(Path(options['source']).parent)
                finally:
                    self._release()
                return
            raise ValueError('This job is no longer available for that action.')

    def delete(self, key: str) -> None:
        with self._lock:
            if self._active_key == key:
                raise ValueError('Wait for this movie to finish dubbing before deleting it.')
            idle = self._active_key is None
            if idle:
                self._reserve(key)
            try:
                if idle:
                    self._recover()
                if self.store.get(key):
                    media = Path(json.loads(self.store.options(key))['source']).parent
                    self.store.delete(key)
                    self._cleanup(media)
            finally:
                if idle:
                    self._release()

    def _cleanup(self, media: Path) -> None:
        if media.parent == self.media_dir.resolve() and not media.is_symlink():
            shutil.rmtree(media, ignore_errors=True)

    def _run(self, key: str, target: Path, settings: Settings, options: dict) -> None:
        video = Path(options['source'])

        def publish(scratch: Path, output: Path) -> None:
            with self._lock:
                if self._stop.is_set():
                    raise DubbingStopped
                scratch.replace(output)
                self.store.finish(key, 'Completed', 'Khmer-dubbed MP4 is ready')

        status = 'Failed'
        message = 'Could not finish generating the Khmer-dubbed video.'
        try:
            dub_video(
                video, options['name'], tuple(Subtitle(**cue) for cue in options['subtitles']), target,
                replace(settings, gemini_tts_model=options['model']), voice=options['voice'],
                keep_background_audio=options['keep_background_audio'], background_volume=options['background_volume'],
                voice_volume=options['voice_volume'], crop=options['crop'],
                voice_overrides={int(number): voice for number, voice in options['voice_overrides'].items()},
                swap_auto_gender=bool(options.get('swap_auto_gender', False)),
                cache_dir=self.cache_dir, legacy_cache=self.legacy_cache, state=(self.store, key),
                stop=self._stop, publish=publish, work_root=video.parent,
            )
            status = 'Completed'
        except DubbingStopped:
            pass
        except (TTSError, FFmpegError, ValueError) as exc:
            message = str(exc)
        except OSError:
            message = 'Could not read or write the export. Check disk space and folder permissions.'
        except Exception as exc:
            logger.error('Dubbing job %s failed (%s)', key, type(exc).__name__)
        finally:
            with self._lock:
                try:
                    if status != 'Completed':
                        status = self._requested or status
                        self.store.finish(key, status, {
                            'Paused': 'Ready to resume', 'Cancelled': 'Cancelled', 'Failed': 'Dubbing stopped',
                        }[status], message if status == 'Failed' else '')
                    if status in ('Completed', 'Cancelled'):
                        self._cleanup(video.parent)
                finally:
                    self._release()
