from unittest import TestCase
from unittest.mock import patch

from google.genai.errors import ClientError, ServerError

from core.translator import translate_subtitles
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
    def test_gemini_falls_back_immediately_on_429_rate_limit(self, client, sleep):
        request = client.return_value.models.generate_content
        ok = request.return_value
        ok.text = '[{"id": 1, "text": "សួស្តី"}]'
        request.side_effect = [ClientError(429, {}), ok]

        service = GeminiService("test-key", "gemini-3.5-flash-lite", "Translate")
        result = service.translate([{"id": 1, "text": "你好"}], "zh")

        self.assertEqual(result, [{"id": 1, "text": "សួស្តី"}])
        called_models = [call.kwargs["model"] for call in request.call_args_list]
        self.assertEqual(called_models, ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"])
        sleep.assert_not_called()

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
