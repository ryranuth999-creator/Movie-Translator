import json
import wave
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from config.settings import Settings
from core.speech_recognition import recognize_mandarin, recognize_speech
from models.subtitle_model import ChineseSubtitleSegment, Subtitle
from services.whisper_service import SpeechSegment, WhisperError, load_model, transcribe


def spoken_segment(start, end, text, words=None):
    return SimpleNamespace(start=start, end=end, text=text, words=words)


def speech_word(start, end, text):
    return SimpleNamespace(start=start, end=end, word=text)


class SpeechRecognitionTests(TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))

    def wav(self, *, seconds=1, rate=16000):
        audio = self.folder / "audio.wav"
        with wave.open(str(audio), "wb") as output:
            output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            output.writeframes(b"\0\0" * rate * seconds)
        return audio

    def test_mandarin_uses_vad_and_rejoins_dialogue_across_windows(self):
        audio = self.wav(seconds=9)
        model = Mock()
        input_lengths = []
        info = SimpleNamespace(language="zh")
        outputs = iter((
            [spoken_segment(0.8, 1.8, " 早上好。 "), spoken_segment(3.72, 4.4, "你好。", [
                speech_word(3.72, 3.95, "你"), speech_word(4.04, 4.4, "好。"),
            ])],
            [spoken_segment(0.72, 1.4, "你好。", [
                speech_word(0.72, 0.95, "你"), speech_word(1.04, 1.4, "好。"),
            ])],
            [spoken_segment(1.2, 2.4, " 再见。 ")],
        ))

        def infer(samples, **options):
            input_lengths.append(len(samples))
            self.assertEqual(options["language"], "zh")
            self.assertEqual(options["task"], "transcribe")
            self.assertTrue(options["vad_filter"])
            self.assertTrue(options["word_timestamps"])
            return iter(next(outputs)), info

        model.transcribe.side_effect = infer
        with patch("services.whisper_service.load_model", return_value=model) as load:
            segments = recognize_mandarin(audio, model_name="medium", chunk_seconds=4)

        load.assert_called_once_with("medium", "cpu")
        self.assertEqual(input_lengths, [80000, 96000, 32000])
        self.assertEqual([cue.segment_id for cue in segments], [1, 2, 3])
        self.assertEqual([cue.chinese_text for cue in segments], ["早上好。", "你好。", "再见。"])
        self.assertAlmostEqual(segments[1].start_time, 3.72)
        self.assertAlmostEqual(segments[1].end_time, 4.4)
        self.assertAlmostEqual(segments[2].start_time, 8.2)
        self.assertEqual(segments[2].end_time, 9.0)
        self.assertEqual(json.loads(json.dumps(asdict(segments[0]), ensure_ascii=False)), {
            "segment_id": 1, "start_time": 0.8, "end_time": 1.8, "chinese_text": "早上好。",
        })

    def test_reports_silence_and_invalid_audio(self):
        model = Mock()
        model.transcribe.return_value = (iter(()), SimpleNamespace(language="zh"))
        with patch("services.whisper_service.load_model", return_value=model):
            with self.assertRaisesRegex(WhisperError, "no speech segments"):
                recognize_mandarin(self.wav())

        with patch("services.whisper_service.load_model") as load:
            with self.assertRaisesRegex(WhisperError, "16 kHz mono"):
                recognize_mandarin(self.wav(rate=8000))
            with self.assertRaisesRegex(WhisperError, "Could not read the WAV"):
                recognize_mandarin(self.folder / "missing.wav")
            load.assert_not_called()

    def test_reports_truncated_wav_and_lazy_inference_error(self):
        audio = self.wav()
        with audio.open("r+b") as output:
            output.truncate(audio.stat().st_size - 100)
        with patch("services.whisper_service.load_model") as load:
            with self.assertRaisesRegex(WhisperError, "ended before all declared audio"):
                recognize_mandarin(audio)
            load.return_value.transcribe.return_value = (self.failed_segments(), SimpleNamespace(language="zh"))
            with self.assertRaisesRegex(WhisperError, "transcription failed near 0 seconds on cpu") as error:
                recognize_mandarin(self.wav())
            self.assertIsInstance(error.exception.__cause__, RuntimeError)

    @staticmethod
    def failed_segments():
        yield spoken_segment(0.1, 0.2, "好")
        raise RuntimeError("backend failure")

    def test_validates_device_and_chunk_length(self):
        audio = self.wav()
        with self.assertRaisesRegex(WhisperError, "Choose 'cpu' or 'cuda'"):
            recognize_mandarin(audio, device="gpu")
        with self.assertRaisesRegex(WhisperError, "positive whole number"):
            recognize_mandarin(audio, chunk_seconds=0)

    def test_uses_cpu_int8_and_cuda_float16_for_selected_models(self):
        load_model.cache_clear()
        self.addCleanup(load_model.cache_clear)
        with patch("faster_whisper.WhisperModel") as whisper, patch("ctranslate2.get_cuda_device_count", return_value=1):
            load_model("small", "cpu")
            whisper.assert_called_with("small", device="cpu", compute_type="int8")
            load_model("large-v3", "cuda")
            whisper.assert_called_with("large-v3", device="cuda", compute_type="float16")
        load_model.cache_clear()
        with patch("ctranslate2.get_cuda_device_count", return_value=0):
            with self.assertRaisesRegex(WhisperError, "No NVIDIA CUDA device"):
                load_model("medium", "cuda")

    def test_legacy_pipeline_can_transcribe_another_language(self):
        audio = self.folder / "audio.wav"
        settings = Settings()
        with patch("core.speech_recognition.transcribe", return_value=([SpeechSegment(1.25, 2.5, "សួស្តី")], "km")):
            subtitles, language = recognize_speech(audio, settings, "km")
        self.assertEqual(subtitles, (Subtitle(1250, 2500, "សួស្តី", "សួស្តី"),))
        self.assertEqual(language, "km")

    def test_model_requires_increasing_finite_times(self):
        for start, end in ((1.0, 1.0), (-1.0, 1.0), (0.0, float("inf"))):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                ChineseSubtitleSegment(1, start, end, "你好")

    def test_filters_whisper_hallucination_loops_and_micro_glitches(self):
        audio = self.wav(seconds=10)
        model = Mock()
        hallucinated = [
            spoken_segment(1.0, 1.04, "五点二十年"),  # 40 ms micro-glitch
            spoken_segment(2.0, 2.8, "五点二十年"),
            spoken_segment(3.0, 3.8, "五点二十年"),
            spoken_segment(4.0, 4.8, "五点二十年"),
            spoken_segment(5.0, 5.8, "五点二十年"),
            spoken_segment(6.5, 7.5, "你好"),
        ]

        def infer(samples, **options):
            self.assertFalse(options["condition_on_previous_text"])
            return iter(hallucinated), SimpleNamespace(language="zh")

        model.transcribe.side_effect = infer
        with patch("services.whisper_service.load_model", return_value=model):
            segments, _ = transcribe(audio, "small", "cpu", "zh")
        self.assertEqual([s.text for s in segments], ["五点二十年", "五点二十年", "你好"])

    def test_auto_detect_does_not_lock_low_confidence_or_km_on_noisy_first_window(self):
        audio = self.wav(seconds=9)
        model = Mock()
        seen_languages = []
        outputs = iter((
            ([spoken_segment(0.5, 1.2, "uh...")], SimpleNamespace(language="km", language_probability=0.25)),
            ([spoken_segment(1.0, 2.5, "你好，欢迎来到这里")], SimpleNamespace(language="zh", language_probability=0.92)),
            ([spoken_segment(1.0, 2.0, "谢谢")], SimpleNamespace(language="zh", language_probability=0.95)),
        ))

        def infer(samples, **options):
            seen_languages.append(options["language"])
            segs, info = next(outputs)
            return iter(segs), info

        model.transcribe.side_effect = infer
        with patch("services.whisper_service.load_model", return_value=model):
            _, detected = transcribe(audio, "small", "cpu", None, chunk_seconds=4)
        self.assertEqual(seen_languages, [None, None, "zh"])
        self.assertEqual(detected, "zh")
