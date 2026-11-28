import streamlit as st

from config.settings import load_settings
from frontend.components import icon, page_heading, status_markup, workspace
from frontend.demo import DemoPreferences


page_heading("Settings", "Check processing configuration and set subtitle preferences.")

session = workspace()
settings = load_settings()
if notice := st.session_state.pop("demo_settings_notice", None):
    st.success(notice)

preferences, context = st.columns([1.5, 1], gap="medium")
with preferences:
    with st.container(key="preference_card"):
        st.subheader("Subtitle preferences", anchor=False)
        with st.form("demo_settings", border=False):
            show_chinese = st.toggle("Show original dialogue in translation previews", value=session.preferences.show_chinese)
            bilingual = st.toggle("Include original dialogue in SRT downloads", value=session.preferences.bilingual_srt)
            save = st.form_submit_button("Save preferences", type="primary", icon=":material/save:")
        if save:
            session.preferences = DemoPreferences(show_chinese=show_chinese, bilingual_srt=bilingual)
            st.session_state["demo_settings_notice"] = "Preferences saved."
            st.rerun()
        if session.preferences != DemoPreferences() and st.button("Reset preferences", icon=":material/restart_alt:"):
            session.preferences = DemoPreferences()
            st.session_state["demo_settings_notice"] = "Default preferences restored."
            st.rerun()

with context:
    with st.container(key="settings_context"):
        st.subheader("Processing configuration", anchor=False)
        st.html(status_markup("API key configured" if settings.gemini_api_key else "API key required"))
        st.html(
            '<div class="language-flow"><div><small>Source</small><strong>Any language</strong></div>'
            f'{icon("east")}<div><small>Target</small><strong>Khmer</strong></div></div>'
        )
        st.text(f"Whisper model · {settings.whisper_model}")
        st.text(f"Whisper device · {settings.whisper_device.upper()}")
        st.text(f"Gemini model · {settings.gemini_model}")
        st.text(f"Gemini TTS model · {settings.gemini_tts_model}")
        st.text(f"Gemini TTS · {settings.tts_workers} workers · {settings.gemini_tts_rpm} requests/min")
        st.text(f"Gemini translation · {settings.translation_workers} workers · {settings.gemini_translation_rpm} requests/min")
        st.caption("Set the API key, model, and device in the server environment or the local .env file.")
