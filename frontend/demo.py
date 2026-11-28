from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from time import monotonic
from uuid import NAMESPACE_URL, uuid5

from models.subtitle_model import Subtitle, SubtitleProject
from utils.file_manager import delete_project, list_projects, load_project, new_project, rename_project, save_project


SAMPLE_NAME = "Lanterns at Dusk.mp4"
SAMPLE_VIDEO = Path(__file__).resolve().parents[1] / "static" / "lanterns-sample.mp4"
DEMO_SECONDS = 7.0
STAGES = ("Prepare video", "Transcribe Chinese", "Translate to Khmer", "Build subtitles")
_SAVE_LOCK = Lock()

_LANTERN_DIALOGUE = (
    (850, 3600, "你还记得这条河吗？", "អ្នកនៅចាំទន្លេនេះទេ?"),
    (3950, 6600, "记得。小时候，我们常来这里。", "ចាំ។ កាលនៅក្មេង យើងមកទីនេះញឹកញាប់។"),
    (7200, 9700, "晚上，满街都是灯笼。", "ពេលយប់ គេព្យួរគោមពេញផ្លូវ។"),
    (10400, 12900, "这么多年了，灯还亮着。", "ច្រើនឆ្នាំហើយ គោមនៅតែភ្លឺ។"),
    (13500, 16300, "走吧，船在等我们。", "តោះ ទូកកំពុងចាំយើង។"),
    (16900, 19900, "这一次，我们慢慢走。", "លើកនេះ យើងទៅយឺតៗ។"),
)

_FERRY_DIALOGUE = (
    (900, 3400, "这是最后一班船吗？", "នេះជាទូកជើងចុងក្រោយមែនទេ?"),
    (3950, 6200, "对，你还来得及。", "មែន អ្នកមកទាន់ពេល។"),
    (7000, 10200, "过了江，再给我打电话。", "ឆ្លងទន្លេហើយ ទូរសព្ទមកខ្ញុំផង។"),
    (10900, 13500, "好。你也早点回家。", "បាន។ អ្នកក៏ប្រញាប់ទៅផ្ទះដែរ។"),
)

_LETTER_DIALOGUE = (
    (650, 3300, "这封信是从苏州寄来的。", "សំបុត្រនេះផ្ញើមកពីស៊ូចូវ។"),
    (3900, 7000, "是姐姐写的吗？", "បងស្រីជាអ្នកសរសេរមែនទេ?"),
    (7450, 10500, "她说，花已经开了。", "គាត់ថា ផ្ការីកហើយ។"),
    (11100, 13900, "她还说，想我们了。", "គាត់ក៏ថា នឹកយើងដែរ។"),
    (14200, 17000, "那我们就回去看看她吧。", "អ៊ីចឹង យើងត្រឡប់ទៅសួរសុខទុក្ខគាត់ទៅ។"),
)


def _subtitles(dialogue: tuple) -> tuple[Subtitle, ...]:
    return tuple(Subtitle(start, end, khmer, chinese) for start, end, chinese, khmer in dialogue)


@dataclass(frozen=True)
class DemoJob:
    project: SubtitleProject
    started_at: float | None = None
    revision: int = 0
    saved: bool = False

    @property
    def sample_video(self) -> bool:
        return self.project.sample_video

    @property
    def status(self) -> str:
        return "In progress" if self.started_at is not None else "Completed"

    def progress(self, now: float) -> float:
        if self.started_at is None:
            return 1.0
        return min(1.0, max(0.0, (now - self.started_at) / DEMO_SECONDS))


@dataclass(frozen=True)
class DemoPreferences:
    show_chinese: bool = True
    bilingual_srt: bool = False


class DemoWorkspace:
    """Simulated translations with optional local storage for saved subtitle projects."""

    def __init__(self, output_dir: Path | None = None, *, seed_samples: bool = True) -> None:
        self.preferences = DemoPreferences()
        self._output_dir = output_dir
        self._jobs = {}
        if not seed_samples:
            return
        today = datetime.now(timezone.utc)
        for identifier, filename, age, dialogue, sample_video in (
            ("lanterns", SAMPLE_NAME, 1, _LANTERN_DIALOGUE, True),
            ("ferry", "The Last Ferry.mp4", 3, _FERRY_DIALOGUE, False),
            ("letter", "A Letter from Suzhou.mp4", 6, _LETTER_DIALOGUE, False),
        ):
            if output_dir is not None:
                identifier = uuid5(NAMESPACE_URL, f"urn:khmer-movie-translator:demo:{identifier}").hex
            project = SubtitleProject(
                identifier, filename, today - timedelta(days=age), _subtitles(dialogue), "zh", sample_video,
            )
            self._jobs[identifier] = DemoJob(project)

    def jobs(self) -> list[DemoJob]:
        self._finish_ready_jobs(monotonic())
        if self._output_dir is not None:
            projects = list_projects(self._output_dir)
            saved_ids = {project.id for project in projects}
            for identifier, job in list(self._jobs.items()):
                if job.saved and identifier not in saved_ids:
                    self._jobs.pop(identifier)
            for project in projects:
                current = self._jobs.get(project.id)
                if current is None or not current.saved or current.project != project:
                    revision = current.revision + 1 if current else 0
                    self._jobs[project.id] = DemoJob(project, revision=revision, saved=True)
        return sorted(self._jobs.values(), key=lambda job: job.project.created_at, reverse=True)

    def get(self, job_id: str | None) -> DemoJob | None:
        self._finish_ready_jobs(monotonic())
        return self._jobs.get(job_id)

    def start(self, name: str, *, sample_video: bool = False) -> DemoJob:
        project = replace(new_project(name, (), "zh"), sample_video=sample_video)
        job = DemoJob(project, monotonic())
        self._jobs[project.id] = job
        return job

    def import_subtitles(self, name: str, subtitles: tuple[Subtitle, ...]) -> DemoJob:
        project = new_project(name, subtitles)
        if self._output_dir is not None:
            save_project(project, self._output_dir)
        job = DemoJob(project, saved=self._output_dir is not None)
        self._jobs[project.id] = job
        return job

    def save_subtitles(self, job: DemoJob, subtitles: tuple[Subtitle, ...]) -> DemoJob:
        project = replace(job.project, subtitles=subtitles)
        if self._output_dir is not None:
            with _SAVE_LOCK:
                try:
                    stored = load_project(job.project.id, self._output_dir)
                except FileNotFoundError:
                    stored = None
                if stored is not None and stored.subtitles != job.project.subtitles:
                    raise ValueError("Another session saved this project. Use Reload saved cues to open the latest version.")
                save_project(project, self._output_dir)
        updated = replace(job, project=project, revision=job.revision + 1, saved=self._output_dir is not None)
        self._jobs[job.project.id] = updated
        return updated

    def rename(self, project_id: str, new_name: str) -> DemoJob | None:
        if self._output_dir is not None:
            with _SAVE_LOCK:
                try:
                    updated_project = rename_project(project_id, new_name, self._output_dir)
                except FileNotFoundError:
                    updated_project = None
        else:
            updated_project = None
        current = self._jobs.get(project_id)
        if updated_project is not None:
            updated = (
                replace(current, project=updated_project, revision=current.revision + 1, saved=True)
                if current is not None
                else DemoJob(updated_project, saved=True)
            )
            self._jobs[project_id] = updated
            return updated
        return None

    def delete(self, project_id: str) -> None:
        if self._output_dir is not None:
            with _SAVE_LOCK:
                delete_project(project_id, self._output_dir)
        self._jobs.pop(project_id, None)

    def _finish_ready_jobs(self, now: float) -> None:
        for job_id, job in self._jobs.items():
            if job.started_at is not None and job.progress(now) == 1.0:
                project = replace(job.project, subtitles=_subtitles(_LANTERN_DIALOGUE))
                self._jobs[job_id] = replace(job, project=project, started_at=None)
