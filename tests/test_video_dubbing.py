import base64
import io
import subprocess
import wave
from threading import Event
from time import monotonic, sleep
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import SkipTest, TestCase
from unittest.mock import patch

import numpy as np
import httpx
from google import genai
from google.genai.errors import ClientError, ServerError

from config.settings import Settings
from core.audio_extractor import get_video_duration
from core.dubbing_jobs import DubbingWorker
from core.video_dubber import _normalize_cue_loudness, _render_voice_track, _trim_silence, dub_video, estimate_pitch_hz
from models.subtitle_model import Subtitle
from services.ffmpeg_service import (
    FFmpegError,
    add_video_cover,
    add_video_logo,
    build_crop_filter,
    crop_video,
    is_browser_playable_video,
    merge_videos,
    resolve_ffmpeg,
    transcode_for_browser,
    trim_video,
)
from services.tts_service import EdgeTTSService, GeminiTTSService, TTSError, TTSQuotaError


def make_sine_wav(seconds: float = 0.6, sample_rate: int = 24_000, freq: float = 440.0) -> bytes:
    t = np.linspace(0.0, seconds, int(sample_rate * seconds), endpoint=False, dtype=np.float32)
    samples = (np.sin(2.0 * np.pi * freq * t) * 12000.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(samples.tobytes())
    return buffer.getvalue()


class VideoDubbingTests(TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            ffmpeg = resolve_ffmpeg()
        except FFmpegError as exc:
            raise SkipTest(str(exc)) from exc
        fixtures = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.movie = fixtures / "fixture.mp4"
        subprocess.run(
            [
                ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=s=96x64:r=10:d=3",
                "-f", "lavfi", "-i", "sine=frequency=220:d=3",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(cls.movie),
            ],
            check=True,
        )

    @patch("services.tts_service.sleep")
    @patch("google.genai.Client")
    def test_gemini_tts_decodes_wav_retries_503_and_wraps_raw_pcm(self, client, sleep):
        wav_bytes = make_sine_wav(0.2)
        create = client.return_value.interactions.create
        create.side_effect = [
            ServerError(503, {}),
            SimpleNamespace(output_audio=SimpleNamespace(data=base64.b64encode(wav_bytes).decode("ascii"))),
        ]
        service = GeminiTTSService("test-key", "gemini-3.8-flash-lite-tts")

        result = service.synthesize("សួស្តី", "Kore")
        self.assertEqual(result, wav_bytes)
        self.assertEqual(create.call_count, 2)
        sleep.assert_called_once()

        raw_pcm = b"\x00\x01" * 2400
        create.side_effect = [
            SimpleNamespace(output_audio=SimpleNamespace(data=base64.b64encode(raw_pcm).decode("ascii"))),
        ]
        wrapped = service.synthesize("អរគុណ", "Puck")
        self.assertEqual(wrapped[:4], b"RIFF")
        self.assertEqual(wrapped[8:12], b"WAVE")

        create.side_effect = ClientError(401, {"error": {"message": "secret test-key detail"}})
        with self.assertRaisesRegex(TTSError, "HTTP 401") as raised:
            service.synthesize("សួស្តី", "Kore")
        self.assertNotIn("test-key", str(raised.exception))

    @patch("services.tts_service.sleep")
    @patch("google.genai.Client")
    def test_gemini_tts_honors_retry_after_retries_timeout_and_stops_at_daily_quota(self, client, delay):
        create = client.return_value.interactions.create
        result = SimpleNamespace(output_audio=SimpleNamespace(data=base64.b64encode(make_sine_wav()).decode()))
        create.side_effect = [
            ClientError(429, {}, httpx.Response(429, headers={"Retry-After": "8"})),
            httpx.ReadTimeout("Network timeout"),
            result,
        ]
        service = GeminiTTSService("test-key", "test-model")
        self.assertTrue(service.synthesize("សួស្តី"))
        self.assertEqual(create.call_count, 3)
        self.assertEqual(delay.call_args_list[0].args[0], 8)
        self.assertGreaterEqual(delay.call_args_list[1].args[0], 2)

        create.reset_mock()
        delay.reset_mock()
        create.side_effect = ClientError(429, {"message": "Per day quota exceeded"})
        with self.assertRaises(TTSQuotaError):
            service.synthesize("អរគុណ")
        create.assert_called_once()
        delay.assert_not_called()

    def test_interactions_sdk_does_not_retry_a_long_quota_cooldown(self):
        requests = []
        original_client = genai.Client

        def rate_limit(request):
            requests.append(request.url.path)
            return httpx.Response(
                429, headers={"Retry-After": "7200"},
                json={"error": {"message": "Daily quota", "status": "RESOURCE_EXHAUSTED", "code": 429}},
            )

        def mock_client(**options):
            options["http_options"]["httpx_client"] = httpx.Client(transport=httpx.MockTransport(rate_limit))
            return original_client(**options)

        with patch("google.genai.Client", side_effect=mock_client), patch(
            "google.genai._gaos.utils.retries.time.sleep", side_effect=AssertionError("Unexpected SDK retry")
        ):
            service = GeminiTTSService("test-key", "gemini-3.8-flash-lite-tts")
            try:
                with self.assertRaises(TTSQuotaError):
                    service.synthesize("សួស្តី")
            finally:
                service.close()
        self.assertEqual(len(requests), 1)

    def wait_for_dub(self, worker, status):
        deadline = monotonic() + 10
        while monotonic() < deadline:
            job = worker.get("film")
            if job and job.status == status:
                return job
            sleep(0.01)
        self.fail(f"Dubbing did not reach {status}: {job}")

    @patch("core.video_dubber.GeminiTTSService")
    def test_dubbing_retry_persistent_cache_deduplication_and_corruption(self, api):
        root = Path(self.enterContext(TemporaryDirectory()))
        worker = DubbingWorker(root / "output", root / "temp")
        self.addCleanup(lambda: worker.close())
        settings = Settings(gemini_api_key="test-key")
        target = root / "export.mp4"
        first, second = "សួស្តី", "អរគុណ"
        cues = (Subtitle(100, 700, first), Subtitle(950, 1550, second), Subtitle(1850, 2450, first))
        audio = make_sine_wav(0.45)
        calls = []

        def fail_one(text, voice, **kwargs):
            calls.append(text)
            if text == second:
                raise TTSError("Temporary failure")
            return audio

        api.return_value.synthesize.side_effect = fail_one
        worker.start("film", self.movie, self.movie.name, cues, target, settings, voice="Puck")
        failed = self.wait_for_dub(worker, "Failed")
        self.assertCountEqual(calls, [first, second])
        self.assertEqual((failed.completed, failed.cached, failed.failed), (2, 1, 1))
        self.assertFalse(target.exists())
        self.assertNotIn("test-key", worker.store.options("film"))
        worker.close()

        worker = DubbingWorker(root / "output", root / "temp")
        calls.clear()
        api.return_value.synthesize.side_effect = lambda text, voice, **kwargs: (calls.append(text), audio)[1]
        worker.resume("film", settings)
        self.assertEqual(self.wait_for_dub(worker, "Completed").cached, 2)
        self.assertEqual(calls, [second])
        self.assertTrue(target.is_file())
        self.assertAlmostEqual(get_video_duration(target, "mp4"), get_video_duration(self.movie, "mp4"), delta=0.04)

        worker.close()
        worker = DubbingWorker(root / "output", root / "temp")
        with worker.store.connect() as db:
            digest = db.execute("SELECT digest FROM dub_segments WHERE ordinal=1").fetchone()["digest"]
        (worker.cache_dir / f"{digest}.audio").write_bytes(b"damaged")
        edited = (cues[0], Subtitle(950, 1550, "សុខសប្បាយទេ"), cues[2])
        calls.clear()
        worker.start("film", self.movie, self.movie.name, edited, target, settings, voice="Puck")
        self.assertEqual(self.wait_for_dub(worker, "Completed").completed, 3)
        self.assertCountEqual(calls, [first, edited[1].text])

    @patch("core.video_dubber.GeminiTTSService")
    def test_pause_cancel_and_recover_interrupted_dubbing(self, api):
        root = Path(self.enterContext(TemporaryDirectory()))
        worker = DubbingWorker(root / "output", root / "temp")
        self.addCleanup(lambda: worker.close())
        settings = Settings(gemini_api_key="test-key", tts_workers=1)
        target = root / "export.mp4"
        cues = (Subtitle(100, 700, "សួស្តី"), Subtitle(950, 1550, "អរគុណ"))
        started, finish = Event(), Event()
        audio = make_sine_wav(0.45)

        def blocked(text, voice, **kwargs):
            started.set()
            if not finish.wait(5):
                raise TTSError("Test fixture timed out")
            return audio

        api.return_value.synthesize.side_effect = blocked
        worker.start("film", self.movie, self.movie.name, cues, target, settings, voice="Kore")
        self.assertTrue(started.wait(5))
        self.assertEqual(self.wait_for_dub(worker, "In progress").processing, (1,))
        with self.assertRaises(ValueError):
            worker.start("film", self.movie, self.movie.name, cues, target, settings, voice="Kore")
        worker.control("film")
        finish.set()
        paused = self.wait_for_dub(worker, "Paused")
        self.assertEqual(paused.completed, 1)
        self.assertFalse(target.exists())
        worker.close()

        # Recreate the state that a killed server leaves behind during the second request.
        worker.store.finish("film", "In progress", "Generating Khmer speech")
        worker.store.mark("film", [1], "Processing")
        worker = DubbingWorker(root / "output", root / "temp")
        interrupted = self.wait_for_dub(worker, "Interrupted")
        self.assertEqual((interrupted.completed, interrupted.processing), (1, ()))
        started.clear()
        finish.clear()
        api.return_value.synthesize.reset_mock()
        worker.resume("film", settings)
        self.assertTrue(started.wait(5))
        worker.control("film", cancel=True)
        finish.set()
        self.assertEqual(self.wait_for_dub(worker, "Cancelled").completed, 2)
        self.assertFalse(target.exists())
        self.assertEqual(api.return_value.synthesize.call_args.args[0], cues[1].text)
        api.return_value.synthesize.assert_called_once()

    def test_voice_track_enforces_strict_timing_no_overlap_and_no_skipped_cues(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        cues = [
            (Subtitle(100, 900, "បង"), "Kore"),
            (Subtitle(450, 1100, "ប្អូន"), "Puck"),
            (Subtitle(1400, 1550, "សូមរង់ចាំ"), "Puck"),
            (Subtitle(1800, 2100, "អរគុណ"), "Puck"),
        ]
        frequencies = (320, 700, 500, 900)
        audio = [make_sine_wav(seconds, freq=freq) for seconds, freq in zip((.7, .45, 0.5, .25), frequencies)]
        track = root / "voice.wav"
        warnings = _render_voice_track(cues, audio.__getitem__, 2.3, track, None, Event())
        self.assertTrue(any("Segment 3" in line and "sped up" in line for line in warnings))
        with wave.open(str(track), "rb") as wav:
            self.assertEqual(wav.getnframes(), 55_200)
            samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")

        sr = 24_000
        # 1) Never speak before the first character starts (0..100 ms must be silent)
        self.assertFalse(np.any(samples[: int(0.100 * sr)]))
        # 2) Never speak after the last character finishes (2100..2300 ms must be silent)
        self.assertFalse(np.any(samples[int(2.100 * sr) :]))
        # 3) Never speak in silent gaps between scenes (1100..1400 ms and 1550..1800 ms must be silent)
        self.assertFalse(np.any(samples[int(1.100 * sr) : int(1.400 * sr)]))
        self.assertFalse(np.any(samples[int(1.550 * sr) : int(1.800 * sr)]))
        # 4) Segment 3 (1400..1550 ms) is compressed to fit rather than skipped
        self.assertTrue(np.any(samples[int(1.400 * sr) : int(1.550 * sr)]))
        # 5) No overlap between Character 1 (320 Hz) and Character 2 (700 Hz):
        #    during 500..850 ms only Character 2 (700 Hz) should be present, not 320 Hz.
        char2_slice = samples[int(0.500 * sr) : int(0.850 * sr)].astype(float)
        freqs = np.fft.rfftfreq(len(char2_slice), d=1.0 / sr)
        spec = np.abs(np.fft.rfft(char2_slice))
        dom_freq = float(freqs[int(np.argmax(spec))])
        self.assertAlmostEqual(dom_freq, 700.0, delta=25.0)
        #    during 120..400 ms only Character 1 (320 Hz) should be present.
        char1_slice = samples[int(0.120 * sr) : int(0.400 * sr)].astype(float)
        freqs1 = np.fft.rfftfreq(len(char1_slice), d=1.0 / sr)
        spec1 = np.abs(np.fft.rfft(char1_slice))
        dom_freq1 = float(freqs1[int(np.argmax(spec1))])
        self.assertAlmostEqual(dom_freq1, 320.0, delta=25.0)

    def test_dub_video_exports_mp4_with_background_and_replace_modes(self):
        cues = (
            Subtitle(200, 900, "សួស្តីអ្នកទាំងអស់គ្នា", "Hello everyone"),
            Subtitle(1700, 2600, "តោះទៅផ្ទះវិញ", "Let us go home"),
        )
        progress = []
        seen_calls = []

        def fake_tts(text: str, voice: str) -> bytes:
            seen_calls.append((text, voice))
            # Make second cue slightly longer than slot to exercise tempo adjustment
            return make_sine_wav(seconds=1.8 if len(seen_calls) == 2 else 0.7)

        with TemporaryDirectory() as directory:
            out_mix = Path(directory) / "dubbed_mix.mp4"
            dub_video(
                self.movie,
                self.movie.name,
                cues,
                out_mix,
                Settings(),
                voice="Puck",
                keep_background_audio=True,
                synthesize=fake_tts,
                report=lambda fraction, detail: progress.append((fraction, detail)),
            )
            self.assertTrue(out_mix.is_file())
            self.assertGreater(out_mix.stat().st_size, 0)
            self.assertGreater(get_video_duration(out_mix, "mp4"), 2.5)
            self.assertEqual(progress[-1][0], 1.0)
            self.assertEqual(sorted(seen_calls), sorted([("សួស្តីអ្នកទាំងអស់គ្នា", "Puck"), ("តោះទៅផ្ទះវិញ", "Puck")]))

            # Verify TTS cache avoids re-synthesizing identical cues on re-export
            cache_dir = Path(directory) / "tts-cache"
            calls = []

            def counting_tts(text: str, voice: str) -> bytes:
                calls.append((text, voice))
                return make_sine_wav(0.5)

            dub_video(self.movie, self.movie.name, cues, Path(directory) / "c1.mp4", Settings(), cache_dir=cache_dir, synthesize=counting_tts)
            dub_video(self.movie, self.movie.name, cues, Path(directory) / "c2.mp4", Settings(), cache_dir=cache_dir, synthesize=counting_tts)
            self.assertEqual(len(calls), 2)

            # Verify back-to-back cues (<= 250 ms gap) merge into one TTS segment
            tight_cues = (
                Subtitle(100, 900, "សួស្តី", "Hi"),
                Subtitle(950, 1800, "សុខសប្បាយទេ?", "How are you?"),
            )
            merged_calls = []
            dub_video(
                self.movie, self.movie.name, tight_cues, Path(directory) / "merged.mp4", Settings(),
                synthesize=lambda text, voice: (merged_calls.append(text), make_sine_wav(0.6))[1],
            )
            self.assertEqual(merged_calls, ["សួស្តី សុខសប្បាយទេ?"])

            # Verify empty/unpronounceable cues are skipped cleanly without aborting the export
            mixed_cues = (
                Subtitle(100, 900, "骗子！", "骗子！"),
                Subtitle(1700, 2600, "សួស្តី", "Hello"),
            )
            dub_video(
                self.movie, self.movie.name, mixed_cues, Path(directory) / "skipped.mp4", Settings(),
                synthesize=lambda text, voice: b"" if text == "骗子！" else make_sine_wav(0.5),
            )
            self.assertTrue((Path(directory) / "skipped.mp4").is_file())

    def test_auto_character_voice_tracking_separates_male_and_female_speakers(self):
        # Verify pitch estimator distinguishes male (~120 Hz) vs female (~220 Hz)
        sr = 16_000
        t = np.linspace(0.0, 0.8, int(sr * 0.8), endpoint=False, dtype=np.float32)
        male_sig = (np.sin(2.0 * np.pi * 120.0 * t) * 0.4).astype(np.float32)
        female_sig = (np.sin(2.0 * np.pi * 220.0 * t) * 0.4).astype(np.float32)
        self.assertLess(estimate_pitch_hz(male_sig, sr), 150.0)
        self.assertGreater(estimate_pitch_hz(female_sig, sr), 190.0)

        # Build a 2s video: 0-1s at 120 Hz (male), 1-2s at 220 Hz (female)
        ffmpeg = resolve_ffmpeg()
        with TemporaryDirectory() as directory:
            dual_wav = Path(directory) / "dual.wav"
            combined = np.concatenate([male_sig, np.zeros(int(sr * 0.2), dtype=np.float32), female_sig])
            with wave.open(str(dual_wav), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(sr)
                w.writeframes((combined * 30000.0).astype("<i2").tobytes())
            dual_mp4 = Path(directory) / "dual.mp4"
            subprocess.run(
                [
                    ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=s=96x64:r=10:d=2",
                    "-i", str(dual_wav), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-shortest", str(dual_mp4),
                ],
                check=True,
            )

            cues = (
                Subtitle(0, 800, "សួស្តីបងស្រី", "Hi sister"),
                Subtitle(1000, 1800, "សួស្តីប្អូនប្រុស", "Hi brother"),
            )
            assigned = []
            dub_video(
                dual_mp4,
                dual_mp4.name,
                cues,
                Path(directory) / "auto.mp4",
                Settings(),
                voice="auto",
                synthesize=lambda text, voice: (assigned.append((text, voice)), make_sine_wav(0.4))[1],
            )
            self.assertEqual(
                sorted(assigned),
                sorted([("សួស្តីបងស្រី", "km-KH-PisethNeural"), ("សួស្តីប្អូនប្រុស", "km-KH-SreymomNeural")]),
            )

            # Verify 4 distinct characters (2 males + 2 females) get 4 unique consistent Khmer voices
            freqs = (105.0, 150.0, 195.0, 265.0, 105.0, 265.0)
            segs = []
            for f in freqs:
                tt = np.linspace(0.0, 0.45, int(sr * 0.45), endpoint=False, dtype=np.float32)
                segs.append((np.sin(2.0 * np.pi * f * tt) * 0.4).astype(np.float32))
                segs.append(np.zeros(int(sr * 0.15), dtype=np.float32))
            cast_wav = Path(directory) / "cast.wav"
            with wave.open(str(cast_wav), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(sr)
                w.writeframes((np.concatenate(segs) * 30000.0).astype("<i2").tobytes())
            cast_mp4 = Path(directory) / "cast.mp4"
            subprocess.run(
                [
                    ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=s=96x64:r=10:d=4",
                    "-i", str(cast_wav), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-shortest", str(cast_mp4),
                ],
                check=True,
            )
            cast_cues = tuple(
                Subtitle(i * 600, i * 600 + 450, f"ប្រយោគទី {i + 1}", f"Line {i + 1}")
                for i in range(len(freqs))
            )
            cast_voices: dict[str, str] = {}
            dub_video(
                cast_mp4,
                cast_mp4.name,
                cast_cues,
                Path(directory) / "cast_auto.mp4",
                Settings(),
                voice="auto",
                synthesize=lambda text, voice: (cast_voices.setdefault(text, voice), make_sine_wav(0.35))[1],
            )
            self.assertEqual(len(set(cast_voices.values())), 4)
            # Same character speaking again keeps the exact same voice profile
            self.assertEqual(cast_voices["ប្រយោគទី 1"], cast_voices["ប្រយោគទី 5"])
            self.assertEqual(cast_voices["ប្រយោគទី 4"], cast_voices["ប្រយោគទី 6"])

            # Verify piseth-sreymom mode uses pure natural Piseth (male) & Sreymom (female) with no pitch shifts
            dual_cast_voices: dict[str, str] = {}
            dub_video(
                cast_mp4,
                cast_mp4.name,
                cast_cues,
                Path(directory) / "cast_piseth_sreymom.mp4",
                Settings(),
                voice="piseth-sreymom",
                synthesize=lambda text, voice: (dual_cast_voices.setdefault(text, voice), make_sine_wav(0.35))[1],
            )
            self.assertEqual(set(dual_cast_voices.values()), {"km-KH-PisethNeural", "km-KH-SreymomNeural"})
            self.assertEqual(dual_cast_voices["ប្រយោគទី 1"], "km-KH-PisethNeural")
            self.assertEqual(dual_cast_voices["ប្រយោគទី 3"], "km-KH-SreymomNeural")

            # Also verify BinaryIO upload stream and Replace completely mode
            out_replace = Path(directory) / "dubbed_replace.mp4"
            dub_video(
                io.BytesIO(self.movie.read_bytes()),
                "upload.mp4",
                cues,
                out_replace,
                Settings(),
                voice="Kore",
                keep_background_audio=False,
                synthesize=lambda text, voice: make_sine_wav(0.5),
            )
            self.assertTrue(out_replace.is_file())
            self.assertGreater(get_video_duration(out_replace, "mp4"), 2.5)

    def test_trim_silence_removes_tts_leading_and_trailing_padding(self):
        sr = 24_000
        silence = np.zeros(int(sr * 0.3), dtype=np.float32)
        tone = (np.sin(2.0 * np.pi * 440.0 * np.linspace(0, 0.4, int(sr * 0.4), endpoint=False)) * 0.5).astype(np.float32)
        padded = np.concatenate([silence, tone, silence])
        trimmed = _trim_silence(padded, sr)
        self.assertLess(len(trimmed), int(sr * 0.5))
        self.assertGreaterEqual(len(trimmed), len(tone))

        quiet = tone * 0.15
        loud = tone * 1.4
        norm_q = _normalize_cue_loudness(quiet)
        norm_l = _normalize_cue_loudness(loud)
        rms_q = float(np.sqrt(np.mean(norm_q * norm_q)))
        rms_l = float(np.sqrt(np.mean(norm_l * norm_l)))
        self.assertAlmostEqual(rms_q, rms_l, delta=0.04)

    def test_crop_video_and_dub_video_with_crop_shrink_frame_dimensions(self):
        import av

        self.assertIsNone(build_crop_filter(0, 0, 0, 0))
        with self.assertRaises(ValueError):
            build_crop_filter(50, 50, 0, 0)

        with TemporaryDirectory() as directory:
            cropped = Path(directory) / "cropped.mp4"
            crop_video(self.movie, cropped, top_pct=10, bottom_pct=15, left_pct=10, right_pct=10)
            with av.open(str(cropped)) as container:
                stream = container.streams.video[0]
                self.assertLess(stream.width, 96)
                self.assertLess(stream.height, 64)

            dubbed_cropped = Path(directory) / "dubbed_cropped.mp4"
            dub_video(
                self.movie,
                self.movie.name,
                (Subtitle(200, 1200, "សួស្តី", "Hi"),),
                dubbed_cropped,
                Settings(),
                voice="km-KH-SreymomNeural",
                crop=(10, 20, 0, 0),
                synthesize=lambda text, voice: make_sine_wav(0.5),
            )
            with av.open(str(dubbed_cropped)) as container:
                stream = container.streams.video[0]
                self.assertEqual(stream.width, 96)
                self.assertLess(stream.height, 64)

            trimmed = Path(directory) / "trimmed.mp4"
            trim_video(self.movie, trimmed, start_seconds=0.5, end_seconds=2.0)
            trimmed_duration = get_video_duration(trimmed, "mp4")
            self.assertGreater(trimmed_duration, 1.2)
            self.assertLess(trimmed_duration, 1.8)

    def test_non_h264_videos_are_detected_and_transcoded_for_browser_playback(self):
        ffmpeg = resolve_ffmpeg()
        self.assertTrue(is_browser_playable_video(self.movie))
        with TemporaryDirectory() as directory:
            mpeg4_src = Path(directory) / "mpeg4.mp4"
            subprocess.run(
                [
                    ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=s=96x64:r=10:d=1.5",
                    "-f", "lavfi", "-i", "sine=frequency=220:d=1.5",
                    "-c:v", "mpeg4", "-c:a", "aac", str(mpeg4_src),
                ],
                check=True,
            )
            self.assertFalse(is_browser_playable_video(mpeg4_src))

            converted = Path(directory) / "browser.mp4"
            transcode_for_browser(mpeg4_src, converted)
            self.assertTrue(is_browser_playable_video(converted))

            dubbed = Path(directory) / "dubbed_from_mpeg4.mp4"
            dub_video(
                mpeg4_src,
                mpeg4_src.name,
                (Subtitle(100, 900, "សួស្តី", "Hi"),),
                dubbed,
                Settings(),
                voice="km-KH-SreymomNeural",
                synthesize=lambda text, voice: make_sine_wav(0.5),
            )
            self.assertTrue(is_browser_playable_video(dubbed))

    def test_edge_tts_recovers_with_text_variant_and_voice_fallback(self):
        seen: list[tuple[str, str]] = []
        audio = make_sine_wav(0.25)

        async def fake_fetch(module, text: str, voice_spec: str) -> bytes:
            seen.append((text, voice_spec))
            # Fail Piseth completely, succeed once fallback reaches Sreymom
            if voice_spec.startswith("km-KH-PisethNeural"):
                return b""
            return audio

        async def no_sleep(_seconds: float) -> None:
            return None

        with patch.object(EdgeTTSService, "_fetch", side_effect=fake_fetch), patch(
            "services.tts_service.asyncio.sleep", side_effect=no_sleep
        ):
            result = EdgeTTSService().synthesize("ឃើញមានត្រីមួយក្បាល", "km-KH-PisethNeural|+10Hz|+3%")

        self.assertEqual(result, audio)
        self.assertTrue(any(v == "km-KH-PisethNeural|+10Hz|+3%" for _, v in seen))
        self.assertTrue(any(v == "km-KH-PisethNeural" for _, v in seen))
        self.assertEqual(seen[-1][1], "km-KH-SreymomNeural")

    def test_add_video_cover_supports_poster_intro_and_combined_modes(self):
        import av
        from PIL import Image

        with TemporaryDirectory() as directory:
            cover = Path(directory) / "poster.png"
            Image.new("RGBA", (120, 80), (40, 224, 185, 255)).save(cover, format="PNG")

            base_duration = get_video_duration(self.movie, "mp4")

            poster_out = Path(directory) / "poster_only.mp4"
            add_video_cover(self.movie, cover, poster_out, mode="poster")
            self.assertTrue(is_browser_playable_video(poster_out))
            self.assertAlmostEqual(get_video_duration(poster_out, "mp4"), base_duration, delta=0.1)
            with av.open(str(poster_out)) as container:
                self.assertEqual(len(container.streams.video), 2)
                self.assertTrue(container.streams.video[1].disposition.attached_pic)

            combo_out = Path(directory) / "poster_and_intro.mp4"
            add_video_cover(self.movie, cover, combo_out, mode="poster_and_intro", intro_seconds=1.5, fit="fill")
            self.assertTrue(is_browser_playable_video(combo_out))
            self.assertAlmostEqual(get_video_duration(combo_out, "mp4"), base_duration + 1.5, delta=0.25)
            with av.open(str(combo_out)) as container:
                self.assertEqual(len(container.streams.video), 2)
                self.assertTrue(container.streams.video[1].disposition.attached_pic)
                self.assertEqual(len(container.streams.audio), 1)

            intro_out = Path(directory) / "intro_only.mp4"
            add_video_cover(self.movie, cover, intro_out, mode="intro", intro_seconds=1.0, fit="fit")
            self.assertTrue(is_browser_playable_video(intro_out))
            self.assertAlmostEqual(get_video_duration(intro_out, "mp4"), base_duration + 1.0, delta=0.25)
            with av.open(str(intro_out)) as container:
                self.assertEqual(len(container.streams.video), 1)
                self.assertEqual(len(container.streams.audio), 1)

    def test_add_video_logo_overlays_transparent_png_at_top_left(self):
        import av
        from PIL import Image

        with TemporaryDirectory() as directory:
            logo = Path(directory) / "brand.png"
            # Bright red square logo with full opacity
            Image.new("RGBA", (40, 40), (240, 20, 20, 255)).save(logo, format="PNG")
            out = Path(directory) / "with_logo.mp4"

            add_video_logo(
                self.movie,
                logo,
                out,
                position="top-left",
                size_pct=25.0,
                opacity=1.0,
                margin_x_pct=2.0,
                margin_y_pct=2.0,
            )
            self.assertTrue(is_browser_playable_video(out))
            with av.open(str(out)) as container:
                self.assertEqual(len(container.streams.video), 1)
                self.assertEqual(len(container.streams.audio), 1)
                frame = next(container.decode(video=0)).to_image().convert("RGB")
                # Top-left area where logo sits should now be strongly red; bottom-right stays black
                tl_r, tl_g, tl_b = frame.getpixel((10, 10))
                br_r, br_g, br_b = frame.getpixel((frame.width - 5, frame.height - 5))
                self.assertGreater(tl_r, 150)
                self.assertLess(tl_g, 80)
                self.assertLess(br_r, 40)

    def test_merge_videos_combines_up_to_five_mixed_clips_into_one_synced_mp4(self):
        import av

        ffmpeg = resolve_ffmpeg()
        with TemporaryDirectory() as directory:
            # Build 3 clips with different resolutions/audio (one clip silent) and merge them
            c1 = Path(directory) / "c1.mp4"
            c2 = Path(directory) / "c2.mp4"
            c3 = Path(directory) / "c3.mp4"
            subprocess.run(
                [ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=96x64:r=10:d=1",
                 "-f", "lavfi", "-i", "sine=frequency=220:d=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(c1)],
                check=True,
            )
            subprocess.run(
                [ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=128x96:r=15:d=1",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", str(c2)],
                check=True,
            )
            subprocess.run(
                [ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=c=green:s=64x64:r=10:d=1",
                 "-f", "lavfi", "-i", "sine=frequency=440:d=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(c3)],
                check=True,
            )

            merged = Path(directory) / "merged.mp4"
            merge_videos([c1, c2, c3], merged)
            self.assertTrue(is_browser_playable_video(merged))
            self.assertAlmostEqual(get_video_duration(merged, "mp4"), 3.0, delta=0.3)
            with av.open(str(merged)) as container:
                self.assertEqual(len(container.streams.video), 1)
                self.assertEqual(len(container.streams.audio), 1)
                self.assertEqual(container.streams.video[0].width, 96)
                self.assertEqual(container.streams.video[0].height, 64)
