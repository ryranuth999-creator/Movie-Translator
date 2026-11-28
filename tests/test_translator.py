import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from unittest import TestCase
from unittest.mock import patch

from google.genai.errors import ClientError, ServerError

from core.translator import TranslationCache, translate_subtitles
from models.subtitle_model import Subtitle
from services.gemini_service import GeminiError, GeminiService


class TranslatorTests(TestCase):
    def test_batch_ids_and_timing_survive_reordered_results(self):
        subtitles = (
            Subtitle(0, 1500, "Hello!"),
            Subtitle(1500, 2500, "Come in."),
            Subtitle(2600, 4000, "Thank you."),
        )
        translations = {1: "សួស្តី!", 2: "ចូលមក។", 3: "អរគុណ។"}
        requests = []
        progress = []

        def translate_batch(cues, language):
            requests.append((cues, language))
            return [{"id": cue["id"], "text": translations[cue["id"]]} for cue in reversed(cues)]

        result = translate_subtitles(subtitles, "en", translate_batch, progress.append, batch_size=2)

        self.assertEqual([len(cues) for cues, _ in requests], [2, 1])
        self.assertEqual(requests[1], ([{"id": 3, "text": "Thank you."}], "en"))
        self.assertEqual(progress, [2 / 3, 1])
        self.assertEqual(
            result,
            (
                Subtitle(0, 1500, "សួស្តី!", "Hello!"),
                Subtitle(1500, 2500, "ចូលមក។", "Come in."),
                Subtitle(2600, 4000, "អរគុណ។", "Thank you."),
            ),
        )

    def test_incomplete_or_invalid_provider_responses_fail(self):
        subtitles = (Subtitle(0, 1500, "Hello!"),)
        responses = (
            {},
            [],
            [{"id": True, "text": "សួស្តី!"}],
            [{"id": 2, "text": "សួស្តី!"}],
            [{"id": 1, "text": " "}],
            [{"id": 1, "text": "សួស្តី!"}, {"id": 1, "text": "អរគុណ។"}],
        )
        for response in responses:
            with self.subTest(response=response), self.assertRaises(GeminiError):
                translate_subtitles(subtitles, "en", lambda cues, language: response)

    @patch("services.gemini_service.sleep")
    @patch("google.genai.Client")
    def test_gemini_retries_a_temporary_server_error(self, client, sleep):
        request = client.return_value.models.generate_content
        request.side_effect = [ServerError(503, {}), request.return_value]
        request.return_value.text = '[{"id": 1, "text": "សួស្តី"}]'

        result = GeminiService("test-key", "test-model", "Translate").translate([{"id": 1, "text": "你好"}], "zh")

        self.assertEqual(result, [{"id": 1, "text": "សួស្តី"}])
        self.assertEqual(request.call_count, 2)
        self.assertEqual(request.call_args_list[0], request.call_args_list[1])
        sleep.assert_called_once()

    @patch("services.gemini_service.sleep")
    @patch("google.genai.Client")
    def test_gemini_stops_retrying_and_redacts_provider_details(self, client, sleep):
        request = client.return_value.models.generate_content
        service = GeminiService("test-key", "test-model", "Translate")
        for code, error, attempts in ((503, ServerError, 3), (402, ClientError, 1)):
            with self.subTest(code=code):
                request.reset_mock()
                sleep.reset_mock()
                request.side_effect = error(code, {"error": {"message": "private diagnostic"}})
                with self.assertRaisesRegex(GeminiError, f"HTTP {code}") as raised:
                    service.translate([{"id": 1, "text": "你好"}], "zh")
                self.assertNotIn("private diagnostic", str(raised.exception))
                self.assertEqual(request.call_count, attempts)
                self.assertEqual(sleep.call_count, attempts - 1)

    @patch("services.gemini_service.sleep")
    @patch("google.genai.Client")
    def test_gemini_falls_back_to_secondary_model_after_503_exhaustion(self, client, sleep):
        request = client.return_value.models.generate_content
        ok = request.return_value
        ok.text = '[{"id": 1, "text": "សួស្តី"}]'
        request.side_effect = [ServerError(503, {}), ServerError(503, {}), ServerError(503, {}), ok]

        service = GeminiService("test-key", "gemini-3.5-flash-lite", "Translate")
        result = service.translate([{"id": 1, "text": "你好"}], "zh")

        self.assertEqual(result, [{"id": 1, "text": "សួស្តី"}])
        called_models = [call.kwargs["model"] for call in request.call_args_list]
        self.assertEqual(
            called_models,
            ["gemini-3.5-flash-lite", "gemini-3.5-flash-lite", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"],
        )

    @patch("services.gemini_service.sleep")
    @patch("google.genai.Client")
    def test_gemini_backs_off_and_retries_temporary_429(self, client, sleep):
        request = client.return_value.models.generate_content
        ok = request.return_value
        ok.text = '[{"id": 1, "text": "សួស្តី"}]'
        request.side_effect = [ClientError(429, {}), ok]

        service = GeminiService("test-key", "gemini-3.5-flash-lite", "Translate")
        result = service.translate([{"id": 1, "text": "你好"}], "zh")

        self.assertEqual(result, [{"id": 1, "text": "សួស្តី"}])
        called_models = [call.kwargs["model"] for call in request.call_args_list]
        self.assertEqual(called_models, ["gemini-3.5-flash-lite", "gemini-3.5-flash-lite"])
        sleep.assert_called_once()

    def test_retries_cues_returned_in_thai_or_source_language(self):
        subtitles = (
            Subtitle(0, 1000, "你好"),
            Subtitle(1000, 2000, "小样"),
            Subtitle(2000, 3000, "绝好"),
        )
        calls = []

        def translate_batch(cues, language):
            calls.append([cue["id"] for cue in cues])
            if len(calls) == 1:
                return [
                    {"id": 1, "text": "សួស្តី"},
                    {"id": 2, "text": "ไอ้หนูเอ๊ย"},
                    {"id": 3, "text": "绝好"},
                ]
            return [
                {"id": 2, "text": "អាក្មេងនេះ"},
                {"id": 3, "text": "ល្អណាស់"},
            ]

        result = translate_subtitles(subtitles, "zh", translate_batch, batch_size=24)

        self.assertEqual(calls, [[1, 2, 3], [2, 3]])
        self.assertEqual([cue.text for cue in result], ["សួស្តី", "អាក្មេងនេះ", "ល្អណាស់"])

    def test_rejects_mixed_english_and_khmer_until_pure_khmer(self):
        subtitles = (Subtitle(0, 1000, "OK brother"),)
        attempts = []

        def translate_batch(cues, language):
            attempts.append(len(attempts) + 1)
            if len(attempts) == 1:
                return [{"id": 1, "text": "OK បង"}]
            return [{"id": 1, "text": "យល់ព្រម បង"}]

        result = translate_subtitles(subtitles, "en", translate_batch)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(result[0].text, "យល់ព្រម បង")

    def test_recovers_missing_cues_from_partial_batch_response(self):
        subtitles = (
            Subtitle(0, 1000, "Hello"),
            Subtitle(1000, 2000, "Thank you"),
            Subtitle(2000, 3000, "Goodbye"),
        )
        calls = []

        def translate_batch(cues, language):
            ids = [c["id"] for c in cues]
            calls.append(ids)
            if ids == [1, 2, 3]:
                # Simulate Gemini dropping cue 2 in a batch
                return [{"id": 1, "text": "សួស្តី"}, {"id": 3, "text": "លាហើយ"}]
            return [{"id": 2, "text": "អរគុណ"}]

        result = translate_subtitles(subtitles, "en", translate_batch, batch_size=24)
        self.assertEqual(calls, [[1, 2, 3], [2]])
        self.assertEqual([c.text for c in result], ["សួស្តី", "អរគុណ", "លាហើយ"])

    def test_script_retry_is_bounded_to_one_batch_pass(self):
        subtitles = (
            Subtitle(0, 1000, "VIP room"),
            Subtitle(1000, 2000, "TV show"),
        )
        calls = []

        def translate_batch(cues, language):
            calls.append([c["id"] for c in cues])
            return [{"id": c["id"], "text": f"បន្ទប់ VIP {c['id']}"} for c in cues]

        with self.assertRaisesRegex(GeminiError, "outside the Khmer script"):
            translate_subtitles(subtitles, "en", translate_batch, batch_size=24)
        self.assertEqual(calls, [[1, 2], [1, 2]])

    def test_script_repair_keeps_valid_cues_and_retries_remaining_cues_individually(self):
        subtitles = (
            Subtitle(0, 800, "你好"),
            Subtitle(800, 1800, "VIP包房"),
            Subtitle(1800, 2200, "啊"),
        )
        calls = []

        def translate(cues, language, *, context):
            return [{"id": 1, "text": "សួស្តី"}, {"id": 2, "text": "បន្ទប់ VIP"}, {"id": 3, "text": "!"}]

        def repair(cues, language, *, context, isolated, rejected):
            ids = [cue["id"] for cue in cues]
            calls.append((ids, [cue["id"] for cue in context], isolated, rejected))
            if isolated:
                return [{"id": 3, "text": "អា!"}]
            return [{"id": 2, "text": "បន្ទប់វីអាយភី"}, {"id": 3, "text": "啊!"}]

        result = translate_subtitles(subtitles, "zh", translate, contextual=True, repair_batch=repair)
        self.assertEqual(calls, [
            ([2, 3], [1], False, {2: "បន្ទប់ VIP", 3: "!"}),
            ([3], [1, 2], True, {3: "啊!"}),
        ])
        self.assertEqual([cue.text for cue in result], ["សួស្តី", "បន្ទប់វីអាយភី", "អា!"])
        self.assertEqual([(cue.start_ms, cue.end_ms) for cue in result], [(0, 800), (800, 1800), (1800, 2200)])

    @patch("google.genai.Client")
    def test_gemini_isolated_repair_uses_an_alternate_model_and_explicit_instructions(self, client):
        request = client.return_value.models.generate_content
        request.return_value.text = '[{"id": 2, "text": "បន្ទប់វីអាយភី"}]'
        service = GeminiService("test-key", "gemini-3.5-flash-lite", "Translate subtitles.")
        service.translate([{"id": 2, "text": "VIP包房"}], "zh", rejected={2: "បន្ទប់ VIP"}, isolated=True)

        sent = request.call_args.kwargs
        self.assertEqual(sent["model"], "gemini-3.1-flash-lite")
        self.assertIn("phonetically in Khmer", sent["config"]["system_instruction"])
        self.assertEqual(json.loads(sent["contents"])["previous_translations"], [{"id": 2, "text": "បន្ទប់ VIP"}])

    def test_parallel_batches_cache_success_even_when_an_earlier_batch_fails(self):
        subtitles = tuple(Subtitle(i * 1000, i * 1000 + 850, f"你好 {i}") for i in range(32))
        barrier = Barrier(2, timeout=5)
        calls = []
        completed = Event()

        def first_pass(cues, language, *, context):
            calls.append((cues[0]["id"], context))
            barrier.wait()
            if cues[0]["id"] == 1:
                self.assertTrue(completed.wait(timeout=5))
                raise GeminiError("Temporary API error")
            completed.set()
            return [{"id": cue["id"], "text": "សួស្តី"} for cue in reversed(cues)]

        with TemporaryDirectory() as directory:
            cache = TranslationCache(Path(directory), "model", "prompt")
            with self.assertRaisesRegex(GeminiError, "Temporary API error"):
                translate_subtitles(subtitles, "zh", first_pass, max_workers=2, contextual=True, cache=cache)
            self.assertEqual({number for number, _ in calls}, {1, 17})
            self.assertEqual([cue["id"] for cue in dict(calls)[17]], [12, 13, 14, 15, 16])
            retried = []

            def retry(cues, language, *, context):
                retried.extend(cue["id"] for cue in cues)
                return [{"id": cue["id"], "text": "សួស្តី"} for cue in cues]

            reopened = TranslationCache(Path(directory), "model", "prompt")
            result = translate_subtitles(subtitles, "zh", retry, max_workers=2, contextual=True, cache=reopened)
            self.assertEqual(retried, list(range(1, 17)))
            self.assertEqual([(c.start_ms, c.end_ms, c.source_text) for c in result],
                             [(c.start_ms, c.end_ms, c.text) for c in subtitles])
