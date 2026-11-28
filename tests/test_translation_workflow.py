import io
import json
import sqlite3
import subprocess
import wave
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from unittest import SkipTest, TestCase
from unittest.mock import patch

import httpx
from google import genai

from config.settings import Settings
from core.job_store import JobStore
from core.subtitle_editor import import_srt, merge_cues
from core.subtitle_generator import generate_srt
from core.translation_jobs import TranslationJobs
from frontend.demo import DemoWorkspace
from models.subtitle_model import Subtitle
from services.ffmpeg_service import FFmpegError, resolve_ffmpeg
from utils.file_manager import delete_project, load_project, new_project, rename_project, save_project


class TranslationWorkflowTests(TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            ffmpeg = resolve_ffmpeg()
        except FFmpegError as exc:
            raise SkipTest(str(exc)) from exc
        fixtures = Path(cls.enterClassContext(TemporaryDirectory()))
        movie = fixtures / "fixture.mp4"
        subprocess.run(
            [ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=s=96x64:r=10:d=3",
             "-f", "lavfi", "-i", "sine=d=3", "-c:v", "mpeg4", "-c:a", "aac", str(movie)],
            check=True,
        )
        cls.movie_bytes = movie.read_bytes()

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.root / "output"
        self.temp = self.root / "temp"
        self.worker = TranslationJobs(self.output, self.temp)
        self.addCleanup(lambda: self.worker.close())
        self.settings = Settings(gemini_api_key="test-key", gemini_model="test-model", gemini_translation_rpm=60_000)

    def wait_for(self, identifier, status):
        deadline = monotonic() + 10
        while monotonic() < deadline:
            job = self.worker.store.get(identifier)
            if job.status == status:
                return job
            sleep(.02)
        self.fail(f"Job did not reach {status}: {self.worker.store.get(identifier)}")

    def test_upload_retry_restart_editor_and_export(self):
        transcript = tuple(Subtitle(i * 100, i * 100 + 90, f"对白 {i}", f"对白 {i}") for i in range(25))
        requests = []
        reject_second_batch = True
        original_client = genai.Client

        def simulate_gemini(request):
            body = json.loads(request.content)
            payload = json.loads(body["contents"][0]["parts"][0]["text"])
            self.assertEqual(payload["source_language"], "zh")
            self.assertEqual(set(payload), {"source_language", "cues", "scene_context"})
            ids = [item["id"] for item in payload["cues"]]
            self.assertTrue(all(item["end_ms"] > item["start_ms"] for item in payload["cues"]))
            self.assertFalse(set(ids) & {item["id"] for item in payload["scene_context"]})
            requests.append(ids)
            if reject_second_batch and ids[0] == 17:
                return httpx.Response(429, json={"error": {
                    "code": 429, "message": "private provider detail test-key per day limit", "status": "RESOURCE_EXHAUSTED",
                }})
            translated = [{"id": cue_id, "text": "សួស្តី ខ្មែរ"} for cue_id in ids]
            return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps(translated)}]}}]})

        def client(**kwargs):
            kwargs["http_options"]["httpx_client"] = httpx.Client(transport=httpx.MockTransport(simulate_gemini))
            return original_client(**kwargs)

        def recognize(audio_path, settings, language, *, report):
            self.assertEqual(language, "zh")
            with wave.open(str(audio_path), "rb") as audio:
                self.assertEqual((audio.getnchannels(), audio.getframerate()), (1, 16000))
            report(.5)
            report(1)
            return transcript, "zh"

        with patch("core.translation_jobs.recognize_speech", side_effect=recognize) as recognition, patch("google.genai.Client", side_effect=client):
            identifier = self.worker.start(
                io.BytesIO(self.movie_bytes), "中国电影.mp4", len(self.movie_bytes), self.settings, source_language="zh",
            )
            failed = self.wait_for(identifier, "Failed")
            self.assertEqual(failed.stage, "translate")
            self.assertTrue(failed.can_retry)
            self.assertIn("quota", failed.error)
            self.assertNotIn("test-key", failed.error)
            self.assertEqual(list(self.worker.media_dir.iterdir()), [])
            self.assertEqual(len(self.worker.store.read_checkpoint(identifier)[1]), 16)
            self.worker.close()
            self.worker = TranslationJobs(self.output, self.temp)
            reject_second_batch = False
            self.worker.retry(identifier, self.settings)
            self.wait_for(identifier, "Completed")
            recognition.assert_called_once()
        self.assertEqual(requests[:2].count(list(range(1, 17))), 1)
        self.assertEqual(requests.count(list(range(17, 26))), 2)
        self.assertEqual(self.worker.store.read_checkpoint(identifier), ((), ()))
        project = load_project(identifier, self.output)
        self.assertEqual(project.subtitles[0], Subtitle(0, 90, "សួស្តី ខ្មែរ", "对白 0"))
        self.assertEqual(len(project.subtitles), 25)

        session = DemoWorkspace(self.output, seed_samples=False)
        saved = session.jobs()[0]
        edited = session.save_subtitles(saved, (merge_cues(*saved.project.subtitles[:2]), *saved.project.subtitles[2:]))
        exported = import_srt(generate_srt(edited.project.subtitles).encode("utf-8"))
        self.assertEqual(exported[0], Subtitle(0, 190, "សួស្តី ខ្មែរ\nសួស្តី ខ្មែរ"))
        self.assertEqual(load_project(identifier, self.output), edited.project)
        with closing(sqlite3.connect(self.worker.store.path)) as db, db:
            self.assertNotIn("test-key", str(db.execute("SELECT * FROM jobs").fetchall()))

    def test_invalid_movie_fails_validation_and_cleans_up(self):
        with self.assertLogs("core.translation_jobs", level="WARNING"):
            identifier = self.worker.start(io.BytesIO(b"bad file"), "film.mp4", 8, self.settings)
            failed = self.wait_for(identifier, "Failed")
        self.assertFalse(failed.can_retry)
        self.assertEqual(failed.stage, "validate")
        self.assertFalse(list(self.worker.media_dir.iterdir()))

    def test_restart_cleans_only_interrupted_job_media(self):
        self.worker.close()
        store = JobStore(self.output / ".jobs")
        pending = new_project("movie.mp4", (), "zh")
        store.create(pending)
        stale = self.temp / "translation-jobs" / pending.id
        stale.mkdir()
        (stale / "movie.mp4").write_bytes(b"temporary content")
        keep = stale.parent / "unrelated"
        keep.mkdir()
        self.worker = TranslationJobs(self.output, self.temp)
        self.assertFalse(stale.exists())
        self.assertTrue(keep.exists())
        self.assertEqual(self.worker.store.get(pending.id).status, "Failed")

    def test_auto_detect_and_other_source_languages_survive_retry(self):
        transcript = (
            Subtitle(0, 1500, "안녕하세요", "안녕하세요"),
            Subtitle(1600, 3000, "감사합니다", "감사합니다"),
        )
        seen_languages = []
        fail_first = True
        original_client = genai.Client

        def simulate_gemini(request):
            nonlocal fail_first
            body = json.loads(request.content)
            payload = json.loads(body["contents"][0]["parts"][0]["text"])
            seen_languages.append(payload["source_language"])
            if fail_first:
                fail_first = False
                return httpx.Response(429, json={"error": {"code": 429, "message": "per day limit"}})
            translated = [{"id": item["id"], "text": "សួស្តី"} for item in payload["cues"]]
            return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps(translated)}]}}]})

        def client(**kwargs):
            kwargs["http_options"]["httpx_client"] = httpx.Client(transport=httpx.MockTransport(simulate_gemini))
            return original_client(**kwargs)

        def recognize(audio_path, settings, language, *, report):
            self.assertIsNone(language)
            report(1)
            return transcript, "ko"

        with patch("core.translation_jobs.recognize_speech", side_effect=recognize), patch("google.genai.Client", side_effect=client):
            identifier = self.worker.start(io.BytesIO(self.movie_bytes), "korean-film.mp4", len(self.movie_bytes), self.settings)
            failed = self.wait_for(identifier, "Failed")
            self.assertEqual(failed.project.source_language, "ko")
            self.worker.close()
            self.worker = TranslationJobs(self.output, self.temp)
            self.worker.retry(identifier, self.settings)
            self.wait_for(identifier, "Completed")

        self.assertEqual(seen_languages, ["ko", "ko"])
        project = load_project(identifier, self.output)
        self.assertEqual(project.source_language, "ko")
        self.assertEqual(project.subtitles[0], Subtitle(0, 1500, "សួស្តី", "안녕하세요"))

    def test_explicit_non_chinese_language_and_model_mismatch(self):
        transcript = (Subtitle(0, 1200, "Hello world", "Hello world"),)
        original_client = genai.Client

        def simulate_gemini(request):
            body = json.loads(request.content)
            payload = json.loads(body["contents"][0]["parts"][0]["text"])
            self.assertEqual(payload["source_language"], "en")
            translated = [{"id": item["id"], "text": "សួស្តីពិភពលោក"} for item in payload["cues"]]
            return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps(translated)}]}}]})

        def client(**kwargs):
            kwargs["http_options"]["httpx_client"] = httpx.Client(transport=httpx.MockTransport(simulate_gemini))
            return original_client(**kwargs)

        with patch("core.translation_jobs.recognize_speech", return_value=(transcript, "en")) as recognize, patch("google.genai.Client", side_effect=client):
            identifier = self.worker.start(
                io.BytesIO(self.movie_bytes), "english-film.mp4", len(self.movie_bytes), self.settings, source_language="en",
            )
            self.wait_for(identifier, "Completed")
            self.assertEqual(recognize.call_args.args[2], "en")
        self.assertEqual(load_project(identifier, self.output).source_language, "en")

        with patch("core.translation_jobs.recognize_speech", return_value=(transcript, "en")), self.assertLogs("core.translation_jobs", level="WARNING"):
            mismatch_id = self.worker.start(
                io.BytesIO(self.movie_bytes), "japanese-film.mp4", len(self.movie_bytes), self.settings, source_language="ja",
            )
            failed = self.wait_for(mismatch_id, "Failed")
        self.assertEqual(failed.stage, "speech")
        self.assertIn("Japanese", failed.error)

    def test_legacy_job_store_migrates_missing_source_language_column(self):
        self.worker.close()
        legacy_dir = self.root / "legacy-jobs"
        legacy_dir.mkdir()
        legacy_db = legacy_dir / "translations.sqlite3"
        with closing(sqlite3.connect(legacy_db)) as db, db:
            db.execute("""CREATE TABLE jobs (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, created_at TEXT NOT NULL,
                status TEXT NOT NULL, stage TEXT NOT NULL, progress REAL NOT NULL,
                detail TEXT NOT NULL, error TEXT NOT NULL,
                transcript TEXT, translated TEXT
            )""")
            db.execute(
                "INSERT INTO jobs VALUES (?, 'old.mp4', '2026-11-25T00:00:00+00:00', 'Failed', 'translate', 0.5, '', 'err', '[]', NULL)",
                ("0123456789abcdef0123456789abcdef",),
            )
        store = JobStore(legacy_dir)
        migrated = store.get("0123456789abcdef0123456789abcdef")
        self.assertIsNotNone(migrated)
        self.assertEqual(migrated.project.source_language, "zh")

    def test_delete_project_removes_json_videos_and_job_record(self):
        project = new_project("cleanup-test.mp4", (Subtitle(0, 1000, "សួស្តី", "Hi"),), "en")
        save_project(project, self.output)
        self.worker.store.create(project)
        (self.output / "videos").mkdir(parents=True, exist_ok=True)
        (self.output / "dubbed").mkdir(parents=True, exist_ok=True)
        source_video = self.output / "videos" / f"{project.id}.mp4"
        dubbed_video = self.output / "dubbed" / f"{project.id}.km.mp4"
        source_video.write_bytes(b"video")
        dubbed_video.write_bytes(b"dubbed")

        delete_project(project.id, self.output)
        self.worker.store.delete(project.id)

        self.assertFalse((self.output / f"{project.id}.json").exists())
        self.assertFalse(source_video.exists())
        self.assertFalse(dubbed_video.exists())
        self.assertIsNone(self.worker.store.get(project.id))

    def test_rename_project_preserves_extension_and_updates_job_store(self):
        project = new_project("2026-11-26 22-06-35.mp4", (Subtitle(0, 1000, "សួស្តី", "Hi"),), "zh")
        save_project(project, self.output)
        self.worker.store.create(project)

        renamed = rename_project(project.id, "My Khmer Movie", self.output)
        self.worker.store.rename(project.id, renamed.name)

        self.assertEqual(renamed.name, "My Khmer Movie.mp4")
        self.assertEqual(load_project(project.id, self.output).name, "My Khmer Movie.mp4")
        self.assertEqual(self.worker.store.get(project.id).project.name, "My Khmer Movie.mp4")
