import io
import subprocess
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import SkipTest, TestCase

import av
import numpy as np
from PIL import Image, ImageChops

from core.thumbnail_editor import (
    PLATFORM_PRESETS,
    capture_video_frame,
    default_design,
    load_project_design,
    load_templates,
    make_shifted_srt,
    project_thumbnail_dir,
    render_thumbnail,
    save_project_design,
    save_template,
    save_uploaded_image,
    suggest_video_frames,
)
from services.ffmpeg_service import FFmpegError, crop_percentages_for_aspect, prepend_thumbnail_intro, resolve_ffmpeg


class ThumbnailEditorTests(TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.project_id = "test-project-123"

    def tearDown(self):
        self.temporary.cleanup()

    def png_bytes(self, size=(120, 180), color=(70, 90, 120)):
        image = Image.new("RGB", size, color)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()

    def test_image_upload_validation_and_project_safe_paths(self):
        saved = save_uploaded_image(
            self.project_id, "../background.png", self.png_bytes(), output_dir=self.root,
        )
        self.assertEqual(saved.parent, project_thumbnail_dir(self.project_id, self.root))
        with Image.open(saved) as stored:
            self.assertEqual(stored.size, (120, 180))
        with self.assertRaises(ValueError):
            save_uploaded_image(self.project_id, "background.gif", self.png_bytes(), output_dir=self.root)
        with self.assertRaises(ValueError):
            save_uploaded_image(self.project_id, "background.png", b"not an image", output_dir=self.root)

    def test_rendered_preview_and_png_export_match_and_support_khmer(self):
        source = save_uploaded_image(self.project_id, "movie.png", self.png_bytes(), output_dir=self.root)
        design = default_design()
        design.update({
            "preset": "Custom resolution", "width": 320, "height": 640,
            "title": "រឿងថ្មី", "episode": "ភាគទី ១", "subtitle": "សាច់រឿងថ្មី",
            "page_name": "ពិភពរឿង AI", "output_format": "PNG", "title_size": 46,
        })
        target = project_thumbnail_dir(self.project_id, self.root) / "thumbnail.png"
        preview = render_thumbnail(source, design)
        render_thumbnail(source, design, target)
        self.assertEqual(preview.size, (320, 640))
        with Image.open(target) as exported:
            self.assertEqual(exported.size, preview.size)
            self.assertIsNone(ImageChops.difference(preview, exported.convert("RGB")).getbbox())
        self.assertGreater(sum(count > 0 for count in preview.histogram()), 1)

    def test_platform_presets_and_design_template_round_trip(self):
        self.assertEqual(PLATFORM_PRESETS["Facebook Reels"], (1080, 1920))
        self.assertEqual(PLATFORM_PRESETS["YouTube Video"], (1280, 720))
        self.assertEqual(PLATFORM_PRESETS["Classic · 4:3"], (1440, 1080))
        design = default_design()
        design.update({"title": "រឿងខ្មែរ", "source_image": "source.png"})
        save_project_design(self.project_id, design, self.root)
        loaded = load_project_design(self.project_id, self.root)
        self.assertEqual(loaded["title"], "រឿងខ្មែរ")
        # A reference to a missing file is discarded when the project is restored.
        self.assertEqual(loaded["source_image"], "")
        save_template("Gold Story", design, self.root)
        template = load_templates(self.root)["Gold Story"]
        self.assertEqual(template["title"], "រឿងខ្មែរ")
        self.assertNotIn("source_image", template)

    def test_video_aspect_ratio_crop_presets_calculate_centered_margins(self):
        margins = crop_percentages_for_aspect(1920, 1080, 9 / 16)
        self.assertEqual(margins[:2], (0.0, 0.0))
        self.assertEqual(margins[2], margins[3])
        cropped_width = 1920 * (1 - (margins[2] + margins[3]) / 100)
        self.assertAlmostEqual(cropped_width / 1080, 9 / 16, delta=0.001)
        self.assertEqual(crop_percentages_for_aspect(1920, 1080, 16 / 9), (0.0, 0.0, 0.0, 0.0))

    def test_shifted_srt_moves_both_timestamps(self):
        srt = "1\n00:00:01,200 --> 00:00:02,500\nសួស្តី\n"
        shifted = make_shifted_srt(srt, 1.0)
        self.assertIn("00:00:02,200 --> 00:00:03,500", shifted)

    def make_video(self, path: Path, duration: float = 2.0):
        try:
            ffmpeg = resolve_ffmpeg()
        except FFmpegError as exc:
            raise SkipTest(str(exc)) from exc
        subprocess.run(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                f"color=c=white:s=96x64:r=10:d={duration}", "-f", "lavfi", "-i",
                f"sine=frequency=220:duration={duration}", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-shortest", str(path),
            ],
            check=True,
        )
        return ffmpeg

    def test_frame_capture_and_five_automatic_suggestions(self):
        video = self.root / "white.mp4"
        ffmpeg = self.make_video(video, 3.0)
        captured = capture_video_frame(video, self.project_id, 1.0, binary=ffmpeg, output_dir=self.root)
        self.assertTrue(captured.is_file())
        self.assertGreater(captured.stat().st_size, 100)
        suggestions = suggest_video_frames(video, self.project_id, binary=ffmpeg, output_dir=self.root)
        self.assertEqual(len(suggestions), 5)
        self.assertTrue(all(item["path"].is_file() for item in suggestions))

    def test_thumbnail_intro_is_silent_first_and_preserves_original(self):
        video = self.root / "movie.mp4"
        ffmpeg = self.make_video(video, 2.0)
        thumb = self.root / "thumb.png"
        Image.new("RGB", (96, 64), "gold").save(thumb)
        original_size = video.stat().st_size
        output = self.root / "with_intro.mp4"
        prepend_thumbnail_intro(video, thumb, output, 0.5, binary=ffmpeg)
        self.assertEqual(video.stat().st_size, original_size)
        with av.open(str(output)) as container:
            self.assertEqual((container.streams.video[0].width, container.streams.video[0].height), (96, 64))
            self.assertAlmostEqual(float(container.duration) / 1_000_000, 2.5, delta=0.15)
            audio = np.concatenate([frame.to_ndarray().reshape(-1) for frame in container.decode(audio=0)])
            self.assertLess(float(np.max(np.abs(audio[: int(0.35 * 48_000)]))), 0.02)

