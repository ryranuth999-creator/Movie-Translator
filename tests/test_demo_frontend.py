from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from frontend.demo import DEMO_SECONDS, DemoWorkspace


class DemoWorkspaceTests(TestCase):
    def test_simulated_job_progresses_and_keeps_its_id(self):
        workspace = DemoWorkspace()
        with patch("frontend.demo.monotonic", return_value=100) as clock:
            pending = workspace.start("Chinese movie.mp4")
            self.assertEqual(pending.status, "In progress")
            self.assertFalse(pending.project.subtitles)

            clock.return_value += DEMO_SECONDS / 2
            self.assertEqual(workspace.get(pending.project.id).progress(clock.return_value), 0.5)

            clock.return_value += DEMO_SECONDS / 2
            completed = workspace.get(pending.project.id)
            self.assertEqual(completed.status, "Completed")
            self.assertEqual(completed.project.id, pending.project.id)
            self.assertTrue(completed.project.subtitles[0].source_text)
            self.assertEqual(completed.project.subtitles[0].text, "អ្នកនៅចាំទន្លេនេះទេ?")

    def test_edit_is_preserved_and_isolated_to_one_workspace(self):
        workspace = DemoWorkspace()
        original = workspace.get("lanterns")
        first, *remaining = original.project.subtitles
        subtitles = (replace(first, text="សួស្តី"), *remaining)

        updated = workspace.save_subtitles(original, subtitles)

        self.assertEqual(workspace.get("lanterns"), updated)
        self.assertEqual(updated.revision, 1)
        self.assertEqual(DemoWorkspace().get("lanterns").project.subtitles[0], first)

    def test_saved_edits_reopen_with_preview_and_reject_conflicting_drafts(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            workspace = DemoWorkspace(output)
            original = next(job for job in workspace.jobs() if job.sample_video)
            second_session = DemoWorkspace(output)
            stale = next(job for job in second_session.jobs() if job.sample_video)
            first, *remaining = original.project.subtitles
            edited = (replace(first, text="សួស្តីមិត្ត!\nអរគុណ។"), *remaining)

            saved = workspace.save_subtitles(original, edited)
            reopened = DemoWorkspace(output)
            jobs = [job for job in reopened.jobs() if job.sample_video]
            self.assertEqual(len(jobs), 1)
            self.assertTrue(jobs[0].saved)
            self.assertEqual(jobs[0].project, saved.project)
            with self.assertRaisesRegex(ValueError, "Another session saved"):
                second_session.save_subtitles(stale, stale.project.subtitles[:-1])
            self.assertEqual(next(job for job in second_session.jobs() if job.sample_video).project.subtitles, edited)
