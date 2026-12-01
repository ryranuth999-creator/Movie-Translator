# Khmer Movie Translator

A local Streamlit app for translating Mandarin movie dialogue into timed Khmer subtitles. FFmpeg extracts the audio, Faster-Whisper transcribes it on the server, and Gemini translates the dialogue. The subtitle editor supports UTF-8 SRT and ASS exports.

## Setup

Use Python 3.11 or newer. From the workspace, run the following commands on Linux or macOS.

```bash
cd KhmerMovieTranslator
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
test -e .env || cp .env.example .env
chmod 600 .env
```

Set `GEMINI_API_KEY` in `.env` or in the server environment. The environment takes precedence. `.env.example` lists the supported settings. The defaults are `WHISPER_MODEL=small`, `WHISPER_DEVICE=cpu`, and `GEMINI_MODEL=gemini-3.5-flash-lite`. Install a system `ffmpeg` or use the executable bundled with `imageio-ffmpeg`. [Gemini API key setup](https://ai.google.dev/gemini-api/docs/api-key)

```bash
python -m streamlit run app.py --server.address localhost
```

On Windows PowerShell, create the environment with `py -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`. Use `Copy-Item .env.example .env` if `.env` is missing. Run the install and launch commands with `python` from the active environment.

Open `http://localhost:8501`. The first transcription downloads the selected Whisper model. Use **Settings** to check whether the server has loaded the API key, model, and device.

## Use the app

1. Open **Movie Translator** from the Dashboard and upload an MP4, MKV, MOV, WebM, or AVI with dialogue on its first audio track. Select the source language or use auto-detect. Browser playback depends on the codec. H.264 MP4 is a widely supported preview format.
2. Click **AI Translation**. Transcription reports completed audio windows and translation reports completed cue batches.
3. Open the result in **Subtitle Editor**, refine the Khmer text or timing, and save the project or export an SRT. You can also download the generated SRT directly from Movie Translator.
4. Use **Translation History** to reopen saved projects and failed jobs. After correcting a Gemini error, open the failed job and click **Retry translation**. It resumes after the last saved batch without asking for the video again.

Drafts, attached preview movies, and preferences live in the browser session. Saved projects and retry checkpoints are stored in `output/`. The Streamlit uploader buffers videos in server memory and is configured with a 700 MB upload limit (`server.maxUploadSize` in `.streamlit/config.toml`). [Streamlit upload behavior](https://docs.streamlit.io/knowledge-base/using-streamlit/where-file-uploader-store-when-deleted)

## Subtitle Editor

Search either language, choose a cue, and edit the Khmer text and start and end times. Use **Apply cue** to update the draft and preview. **Add cue** opens a blank cue with an optional Chinese dialogue field. **Merge with next cue** combines both languages and covers the full time range of the two adjacent cues. It uses the next cue in time order even if search hides it.

The editor loads the sample clip or active translated movie when available. Use **Choose preview video** to attach a movie to another project. The player shows Khmer by default and exposes a Chinese caption track when the project includes original dialogue.

In Movie Translator, **Crop** includes centered video aspect-ratio choices for portrait 9:16, square 1:1, landscape 16:9, and classic 4:3, as well as manual edge sliders and presets for subtitles or bars. Choose the target video (uploaded movie or dubbed result), select a ratio, review the crop preview, and apply it. The crop encodes with FFmpeg and changes the selected video. **Duration → Dubbed result** can trim the beginning or end, or remove a middle interval by entering `MM:SS` start and end times. Removing an interval cuts both video and audio and joins the remaining parts using one FFmpeg thread to limit CPU use. These edits change the selected MP4; subtitle cue times and separately downloaded SRT files are not shifted.

The **Reel Studio** tab provides a short export workflow for the original or dubbed video. Choose Facebook Reel (1080 × 1920), square, landscape, or classic 4:3; choose **Fill screen**, **Show full video**, or **Blur sides**; then preview a frame before creating the MP4. Advanced framing and crop percentages for embedded black borders are available in the collapsed **Advanced framing** section. The output is written to `output/reels/`, uses H.264/AAC, and does not overwrite the source. Preview and export share the same FFmpeg layout filters.

**Save project** applies the current edit and writes the complete project to `output/`. Reopen it from the editor or Translation History. **Export SRT** and **Export ASS** download the full draft in UTF-8. ASS uses centisecond timing and the `Noto Sans Khmer` font. Install that font on the playback machine if the player lacks Khmer glyphs.

## Thumbnail Editor

Open **Thumbnail** in Movie Translator after loading a project. The **Cover** source supports **Upload custom image**, **Capture video frame**, or **Automatic frame suggestions**. Frame capture supports the original and dubbed video; automatic suggestions sample the video and prefer frames that are not nearly black. Select a platform preset or a direct 9:16, 1:1, 16:9, or 4:3 cover ratio, then adjust the crop, Khmer or English title, episode label, text style, page name, and optional logo. The preview updates as the settings change. Safe-area guides appear in preview only and are not part of the exported image.

Use **Save design settings** to persist the current project's design, or **Apply thumbnail to project** to save it as the project cover. Designs and generated files live under `output/thumbnails/<project-id>/`; reusable branding templates are stored alongside them. Exports support JPG and PNG. For a dubbed project, the default export is a separate thumbnail download and leaves the MP4 unchanged. **Add thumbnail intro** creates a new MP4 with a silent 0.5–3 second cover at the beginning; it never replaces the dubbed original. Download the SRT from the same selected intro duration to shift cue times consistently. **Video + thumbnail ZIP** packages `movie.mp4`, `thumbnail.jpg`, and the Khmer SRT when available.

Khmer shaping uses Pillow's RAQM layout engine and an installed Khmer font. Noto Sans Khmer is preferred when available, with Kantumruy Pro, Battambang, and Noto Serif Khmer also detected. On Linux, install the system package `fonts-noto-core` (or another Khmer font package) if Khmer text appears missing or incorrectly shaped, then restart Streamlit. Intro encoding and frame extraction are limited to one FFmpeg thread to reduce CPU load; adding an intro re-encodes the new output while preserving the original dubbed file.

## Khmer dubbing and MP4 export

Open **Audio Dub** in Movie Translator to choose a Khmer voice and set the original-audio and Khmer voice levels. Click **AI Dub (Speak Khmer)** and download the result with **Export MP4**. In Subtitle Editor, **Export Khmer-dubbed video** can use the current draft and an attached movie.

Named Gemini voices use one voice per synthesis request. **Auto Gemini voices** and the free Edge auto option estimate recurring voices from source pitch and can misidentify speakers in noisy or overlapping audio. If automatic male and female voices are reversed, open **Voice overrides** and turn on **Swap male/female auto voices** before exporting again. Use cue overrides to pin a named voice for specific dialogue, for example `1, 3-5 = Kore` and `2, 6 = Puck`. The export keeps dialogue within its subtitle timing and reports lines that need nearby time or could not fit. Edit a listed cue and export again to retry it with the new text or timing.

**Pause** stops scheduling new segments and saves results as active calls finish. Open the same project to **Resume** after a pause or server restart. **Retry failed segments** reuses valid completed audio and continues pending requests. **Cancel** keeps reusable generated audio and discards the saved job input. An existing MP4 stays available until a successful export replaces it.

## Processing and storage

Translation and dubbing each run in a background worker. Translation sends up to 16 target cues per request with neighboring source dialogue for context. FFmpeg and Whisper run locally. Gemini receives text, cue IDs, and timings. API keys are read server-side. The local app binds to `localhost` by default.

SQLite stores translation and dubbing status under `output/.jobs/`. Successful translations save timed subtitles in `output/` and preserve the source in `output/videos/`. A failed translation can resume once it has a transcript. Dubbing keeps its private source input under `temp/dub-inputs/` until completion or cancellation. Persist `output/` and `temp/dub-inputs/` if moving the app or using a container.

Audio and translation caches are stored in `output/.cache/`. Changing a voice or model produces a new audio cache entry. Changing subtitle text regenerates the affected grouped speech, and changing volumes reuses speech. Each project can resume from its saved audio even when some cache entries need repair.

Set these values in `.env` or the server environment. Use the Gemini project limits shown in AI Studio when choosing a request rate. Google applies additional token and daily quotas. [Gemini rate limits](https://ai.google.dev/gemini-api/docs/rate-limits)

| Setting | Default |
| --- | --- |
| `GEMINI_TTS_WORKERS` | 2 |
| `GEMINI_TTS_RPM` | 12 requests/min |
| `GEMINI_TRANSLATION_WORKERS` | 2 |
| `GEMINI_TRANSLATION_RPM` | 30 requests/min |

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Start translation is disabled | Add `GEMINI_API_KEY` to `.env` or the server environment, reload the page, and select a movie. |
| Gemini rejects the API key or model | Check `GEMINI_API_KEY`, `GEMINI_MODEL`, and the key's access in Google AI Studio. Open the failed job and retry after correcting the settings. |
| Gemini reports a rate limit, quota, or network error | Check connectivity or quota, then retry. Previously saved batches are reused. |
| Gemini reports an HTTP 5xx error | The app retries common temporary server errors up to twice. If the batch still fails, use **Retry translation** to resume. |
| FFmpeg cannot validate the video | Confirm the upload is complete and has both a video track and an audio track. Choose the Mandarin track as the first audio track before uploading. |
| Whisper cannot load or CUDA is unavailable | Start with `WHISPER_MODEL=small` and `WHISPER_DEVICE=cpu`. The initial download requires internet access. CUDA needs a supported driver and runtime libraries. |
| The movie exceeds the upload limit | Increase Streamlit's `server.maxUploadSize` if the machine has enough RAM and disk space. The disk-backed `prepare_video()` API below also accepts a local path. |
| A job failed before transcription finished | Re-upload the source and start a new job. Retries use the saved transcript once transcription finishes. |
| Another translator server is using the workspace | Reuse the running server or stop it before starting another one for this project. |

## Movie upload and audio extraction

Run the examples from the project directory. Use a system `ffmpeg` executable or install the Python package that provides the bundled executable. Media preparation requires no AI API credentials.

```bash
python -m pip install imageio-ffmpeg
```

Call `prepare_video()` with a local `Path` to read a movie directly from disk. FFmpeg validates that it contains video and audio tracks, obtains the duration in seconds, and extracts the first audio track as mono 16 kHz, 16-bit PCM WAV. Copy the WAV inside the `with` block if you want to keep it.

```python
from pathlib import Path
from shutil import copyfile

from core.video_processor import prepare_video

with prepare_video(Path("movie.mkv")) as movie:
    print(f"Duration: {movie.duration_seconds:.2f} seconds")
    copyfile(movie.audio_path, "movie.wav")
```

For uploads, pass a binary stream and its filename. This also accepts non-seekable streams. Provide the byte size if known so incomplete uploads can be detected, and use `max_upload_bytes` to set a size limit. Stream data is written in 1 MiB chunks. The staged video and temporary WAV are removed when the context exits, including on errors. A local path supplied by the caller stays in place.

```python
from pathlib import Path

from core.video_processor import prepare_video

source = Path("movie.mp4")
with source.open("rb") as upload:
    with prepare_video(upload, name=source.name, size=source.stat().st_size) as movie:
        print(movie.duration_seconds, movie.audio_path)
```

Invalid upload names, empty uploads, and size violations raise `ValueError`. Unreadable media, missing tracks, or FFmpeg failures raise `services.ffmpeg_service.FFmpegError`. Pass `ffmpeg_binary` to select an executable or `timeout` to limit each FFmpeg command in seconds.

## Mandarin speech recognition

Install the backend dependencies with `python -m pip install -r requirements.txt`. Faster-Whisper downloads the selected model the first time you use it and reuses the cached copy. Recognition runs locally and requires no Gemini API key.

```python
import json
from dataclasses import asdict
from pathlib import Path

from core.speech_recognition import recognize_mandarin

segments = recognize_mandarin(Path("movie.wav"), model_name="small", device="cpu")
print(json.dumps([asdict(segment) for segment in segments], ensure_ascii=False, indent=2))
```

Each segment has a one-based `segment_id`, `start_time` and `end_time` in seconds from the start of the file, and `chinese_text`. Recognition uses Whisper's `zh` language setting and Silero VAD. It reads audio in 120-second windows with short overlaps and uses word timestamps to join dialogue across windows. Pass `chunk_seconds` to change the window length.

Select `small`, `medium`, or `large-v3`. Use `device="cpu"` for INT8 or `device="cuda"` for FP16 on a compatible NVIDIA GPU. Check the CUDA, cuBLAS, and cuDNN requirements for your installed CTranslate2 version before selecting CUDA. [Faster-Whisper GPU setup](https://github.com/SYSTRAN/faster-whisper#gpu)

For an MP4, MKV, or MOV, run recognition inside the media preparation context so the temporary WAV remains available during transcription.

```python
from pathlib import Path

from core.speech_recognition import recognize_mandarin
from core.video_processor import prepare_video

with prepare_video(Path("movie.mp4")) as movie:
    segments = recognize_mandarin(movie.audio_path, model_name="medium", device="cpu")
    print(f"{len(segments)} dialogue segments in {movie.duration_seconds:.1f} seconds")
```

Direct audio input must be an uncompressed 16 kHz mono, 16-bit PCM WAV. Catch `services.whisper_service.WhisperError` for missing or invalid audio, no detected speech, unavailable devices, model loading failures, and inference failures.

## Tests

```bash
python -m unittest discover -s tests -v
```

Run `python -m unittest discover -s tests -p 'test_video_processing.py' -v` for media tests only. The tests generate MP4, MKV, and MOV fixtures using FFmpeg and check duration detection, WAV format, stream validation, and cleanup. The full suite also covers demo progress and session isolation, translation batch handling, cue validation, Khmer SRT round trips, and local project history. It requires no API key.

Run `python -m unittest discover -s tests -p 'test_speech_recognition.py' -v` for speech tests only. The tests simulate model responses to verify Mandarin settings, VAD options, timestamp offsets and boundary handling, CPU and CUDA configuration, and error handling. They require no model downloads. To check real recognition and timing, run the CPU example against a WAV containing clear Mandarin dialogue.

Run `python -m unittest discover -s tests -p 'test_translation_workflow.py' -v` to test upload validation, FFmpeg extraction, retry after a simulated Gemini failure, restart recovery, cleanup, saved history, editing, and Unicode SRT export. The workflow tests simulate recognition results and Gemini HTTP responses. For a live test, configure your Gemini key and translate a short Mandarin clip in the app.
