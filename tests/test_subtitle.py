from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from core.subtitle_editor import import_srt, matching_indexes, merge_cues, read_edits
from core.subtitle_generator import generate_ass, generate_srt, generate_webvtt
from models.subtitle_model import Subtitle
from utils.file_manager import list_projects, load_project, new_project, save_project, subtitle_filename
from utils.time_formatter import format_timestamp, parse_timestamp


class SubtitleTests(TestCase):
    def test_utf8_round_trip_preserves_khmer_and_multiline_cues(self):
        subtitles = (Subtitle(1234, 4032, "សួស្តី!\nអរគុណ។"), Subtitle(4099, 6200, "លាហើយ។"))
        rendered = generate_srt(subtitles)

        self.assertIn("00:00:01,234 --> 00:00:04,032", rendered)
        self.assertEqual(import_srt(rendered.replace("\n", "\r\n").encode("utf-8-sig")), subtitles)

    def test_timestamp_handles_long_durations_and_checks_ranges(self):
        self.assertEqual(format_timestamp(360_001_234), "100:00:01,234")
        self.assertEqual(parse_timestamp("100:00:01.234"), 360_001_234)
        with self.assertRaises(ValueError):
            parse_timestamp("00:61:00,000")

    def test_editor_sorts_cues_and_keeps_source_text(self):
        rows = [
            {"Start": "00:00:02,000", "End": "00:00:03,000", "Subtitle": "អរគុណ។", "Original": "Thanks."},
            {"Start": "00:00:00,100", "End": "00:00:01,100", "Subtitle": "សួស្តី!"},
        ]
        first, second = read_edits(rows)
        self.assertEqual(first.start_ms, 100)
        self.assertEqual(second.source_text, "Thanks.")

    def test_editor_rejects_reversed_cue(self):
        with self.assertRaisesRegex(ValueError, "Cue 1.*End time"):
            import_srt(b"1\n00:00:02,000 --> 00:00:01,000\nHello!")

    def test_project_history_round_trip(self):
        project = new_project(r"C:\media\movie.mp4", (Subtitle(0, 1234, "សួស្តី!", "Hello!"),), "en")
        with TemporaryDirectory() as temp:
            output = Path(temp)
            save_project(project, output)
            self.assertEqual(load_project(project.id, output), project)
            self.assertEqual(list_projects(output), [project])
        self.assertEqual(subtitle_filename(project), "movie.km.srt")

    def test_filter_and_merge_keep_both_languages(self):
        first = Subtitle(100, 2100, "សួស្តី!", "你好！")
        second = Subtitle(2200, 4000, "អរគុណ។", "谢谢。")
        self.assertEqual(matching_indexes((first, second), " 谢谢 "), [1])
        self.assertEqual(matching_indexes((first, second), "សួស្តី"), [0])
        self.assertEqual(
            merge_cues(first, second), Subtitle(100, 4000, "សួស្តី!\nអរគុណ។", "你好！\n谢谢。"),
        )

    def test_ass_keeps_unicode_multiline_and_sub_centisecond_cues(self):
        cue = Subtitle(1234, 1235, "សួស្តី, អ្នក!\nអរគុណ។ {字}")
        rendered = generate_ass((cue,)).encode("utf-8-sig").decode("utf-8-sig")
        self.assertIn("ScriptType: v4.00+", rendered)
        self.assertIn("Default,Noto Sans Khmer", rendered)
        self.assertIn(r"Dialogue: 0,0:00:01.23,0:00:01.24,Default,,0,0,0,,សួស្តី, អ្នក!\Nអរគុណ។ \{字\}", rendered)

    def test_preview_tracks_preserve_timing_and_escape_markup(self):
        cue = Subtitle(1234, 3001, "សួស្តី <មិត្ត> & អ្នក", "你好！")
        self.assertEqual(
            generate_webvtt((cue,)), "WEBVTT\n\n00:00:01.234 --> 00:00:03.001\nសួស្តី &lt;មិត្ត&gt; &amp; អ្នក\n",
        )
        self.assertIn("你好！", generate_webvtt((cue,), original=True))
