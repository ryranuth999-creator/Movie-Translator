import io
import subprocess
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import SkipTest, TestCase
from unittest.mock import patch

from config.settings import Settings
from core.video_processor import prepare_video, process_video
from models.subtitle_model import Subtitle
from services.ffmpeg_service import FFmpegError, extract_wav, resolve_ffmpeg


class VideoProcessingTests(TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.ffmpeg = resolve_ffmpeg()
        except FFmpegError as exc:
            raise SkipTest(str(exc)) from exc
        temporary = TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.fixtures = Path(temporary.name)
        cls.video = ["-f", "lavfi", "-i", "color=size=96x64:r=10:d=3.2"]
        cls.audio = ["-f", "lavfi", "-i", "sine=sample_rate=48000:duration=3.2"]
        cls.codecs = ["-c:v", "mpeg4", "-c:a", "aac", "-ac", "2"]
        for extension in ("mp4", "mkv", "mov"):
            cls.make_movie(*cls.video, *cls.audio, *cls.codecs, str(cls.fixtures / f"film.{extension}"))

    @classmethod
    def make_movie(cls, *args, stdout=subprocess.DEVNULL):
        subprocess.run([cls.ffmpeg, "-hide_banner", "-loglevel", "error", *args], check=True, stdout=stdout)

    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.upload_root = root / "uploads"
        self.audio_root = root / "audio"
        self.enterContext(patch("core.video_processor.UPLOAD_DIR", self.upload_root))
        self.enterContext(patch("core.video_processor.TEMP_DIR", self.audio_root))

    def assert_clean(self):
        self.assertEqual(list(self.upload_root.glob("*")), [])
        self.assertEqual(list(self.audio_root.glob("*")), [])

    def test_supported_files_have_duration_and_full_wav(self):
        for extension in ("mp4", "mkv", "mov"):
            with self.subTest(extension=extension):
                source = self.fixtures / f"film.{extension}"
                with prepare_video(source) as movie:
                    self.assertEqual(movie.video_path, source.resolve())
                    self.assertAlmostEqual(movie.duration_seconds, 3.2, delta=0.05)
                    with wave.open(str(movie.audio_path), "rb") as audio:
                        self.assertEqual((audio.getnchannels(), audio.getframerate(), audio.getsampwidth()), (1, 16000, 2))
                        self.assertAlmostEqual(audio.getnframes() / 16000, 3.2, delta=0.05)
                self.assertTrue(source.exists())
                self.assertFalse(movie.audio_path.exists())
                self.assertFalse(self.upload_root.exists())
                self.assert_clean()

    def test_reads_mkv_duration_when_header_has_no_duration(self):
        source = self.fixtures / "streamed.mkv"
        with source.open("wb") as target:
            self.make_movie(*self.video, *self.audio, *self.codecs, "-f", "matroska", "pipe:1", stdout=target)
        with prepare_video(source) as movie:
            self.assertAlmostEqual(movie.duration_seconds, 3.2, delta=0.05)

    def test_nonseekable_upload_uses_bounded_reads_and_safe_temp_names(self):
        class Upload(io.BytesIO):
            def seekable(self):
                return False

            def seek(self, *args):
                raise AssertionError("A non-seekable upload cannot be rewound")

            def read(self, size=-1):
                if not 0 < size <= 1024 * 1024:
                    raise AssertionError(f"Upload requested an unbounded read of {size}")
                return super().read(min(size, 128))

        source = self.fixtures / "film.mp4"
        with Upload(source.read_bytes()) as stream:
            with self.assertRaisesRegex(RuntimeError, "consumer failed"):
                with prepare_video(stream, name=r"..\upload 路.MP4", size=source.stat().st_size) as movie:
                    self.assertEqual(movie.video_path.name, "source.mp4")
                    self.assertEqual(movie.video_path.stat().st_size, source.stat().st_size)
                    self.assertTrue(movie.audio_path.is_file())
                    raise RuntimeError("consumer failed")
            self.assertFalse(stream.closed)
        self.assert_clean()

    def test_rejects_unsupported_empty_limited_and_incomplete_uploads(self):
        cases = (
            (b"bad", "no.exe", None, None, "Choose an MP4"),
            (b"", "movie.mp4", None, None, "empty"),
            (b"test", "movie.mp4", None, 3, "upload limit"),
            (b"test", "movie.mp4", 3, None, "differs from the declared size"),
            (b"test", "movie.mp4", 5, None, "ended before the declared size"),
        )
        for data, name, declared_size, limit, message in cases:
            with self.subTest(name=name, size=declared_size, limit=limit), self.assertRaisesRegex(ValueError, message):
                with prepare_video(io.BytesIO(data), name=name, size=declared_size, max_upload_bytes=limit):
                    self.fail("Invalid upload was accepted")
        self.assert_clean()

    def test_rejects_corrupt_uploads_and_mismatched_container_families(self):
        corrupt = b"This is not a video."
        mislabeled = (self.fixtures / "film.mkv").read_bytes()
        for payload in (corrupt, mislabeled):
            with self.subTest(size=len(payload)), self.assertLogs("services.ffmpeg_service", level="WARNING"):
                with self.assertRaisesRegex(FFmpegError, "inspect the video"):
                    with prepare_video(io.BytesIO(payload), name="movie.mp4"):
                        self.fail("Invalid contents were accepted")
        self.assert_clean()

    def test_requires_video_and_audio_tracks(self):
        video_only = self.fixtures / "video-only.mp4"
        audio_only = self.fixtures / "audio-only.mkv"
        self.make_movie(*self.video, "-c:v", "mpeg4", str(video_only))
        self.make_movie(*self.audio, "-c:a", "pcm_s16le", str(audio_only))
        for file in (video_only, audio_only):
            with self.subTest(file=file.name), self.assertLogs("services.ffmpeg_service", level="WARNING"):
                with self.assertRaisesRegex(FFmpegError, "video track and an audio track"):
                    with prepare_video(file):
                        self.fail("A missing stream was accepted")

    def test_removes_staged_files_when_extraction_fails(self):
        source = self.fixtures / "film.mp4"
        with source.open("rb") as stream:
            with patch("core.video_processor.extract_audio", side_effect=FFmpegError("extraction failed")):
                with self.assertRaisesRegex(FFmpegError, "extraction failed"):
                    with prepare_video(stream, name=source.name, size=source.stat().st_size):
                        self.fail("Extraction failure was ignored")
        self.assert_clean()

    def test_extraction_timeout_preserves_existing_output(self):
        source = self.fixtures / "film.mp4"
        self.audio_root.mkdir()
        target = self.audio_root / "audio.wav"
        target.write_bytes(b"existing result")
        with patch("services.ffmpeg_service.subprocess.run", side_effect=subprocess.TimeoutExpired("ffmpeg", 1)):
            with self.assertRaisesRegex(FFmpegError, "timed out.*extract the audio"):
                extract_wav(source, target, "mov", self.ffmpeg, timeout=1)
        self.assertEqual(list(self.audio_root.iterdir()), [target])
        self.assertEqual(target.read_bytes(), b"existing result")

    def test_translation_pipeline_consumes_the_prepared_wav(self):
        source = self.fixtures / "film.mov"
        cues = (Subtitle(0, 1000, "សួស្តី"),)

        def transcribe(wav_path, settings, language):
            with wave.open(str(wav_path), "rb") as audio:
                self.assertEqual(audio.getframerate(), 16000)
            self.assertEqual(language, "km")
            return cues, "km"

        with source.open("rb") as stream:
            with patch("core.video_processor.recognize_speech", side_effect=transcribe):
                with patch("core.video_processor.save_project", side_effect=lambda project: project):
                    result = process_video(stream, source.name, source.stat().st_size, "km", Settings(), lambda *_: None)
        self.assertEqual(result.subtitles, cues)
        self.assert_clean()
