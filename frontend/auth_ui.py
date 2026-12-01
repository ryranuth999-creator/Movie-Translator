from __future__ import annotations

from html import escape

import streamlit as st

from config.settings import OUTPUT_DIR, load_settings
from core.user_store import UserRecord, UserStore
from frontend.components import icon
from services.telegram_auth_service import TelegramAuthError, send_registration_request, sync_telegram_approvals


@st.cache_resource
def _user_store() -> UserStore:
    return UserStore(OUTPUT_DIR / ".jobs")


def current_user() -> dict | None:
    user = st.session_state.get("auth_user")
    return user if isinstance(user, dict) and user.get("username") else None


def sign_out() -> None:
    st.session_state.pop("auth_user", None)
    st.session_state.pop("pending_registration_username", None)


def _set_signed_in(user: UserRecord) -> None:
    st.session_state["auth_user"] = {
        "id": user.id,
        "username": user.username,
        "full_name": user.full_name,
    }
    st.session_state.pop("pending_registration_username", None)


def render_auth_gate() -> bool:
    """Render Login / Register screen until an approved user signs in. Returns True when signed in."""
    if current_user() is not None:
        return True

    store = _user_store()
    settings = load_settings()
    telegram_enabled = bool(settings.telegram_bot_token and settings.telegram_chat_id)

    _, center, _ = st.columns([1.05, 1.35, 1.05])
    with center:
        st.html(
            '<div class="auth-hero">'
            f'<div class="auth-brand-icon">{icon("movie")}</div>'
            '<h1>Khmer Movie Translator</h1>'
            + (
                '<p>Sign in to open the AI subtitle &amp; voiceover studio, or register for Telegram admin approval.</p>'
                if telegram_enabled
                else '<p>Register a local account to test the subtitle &amp; voiceover studio.</p>'
            )
            + '</div>'
        )

        with st.container(border=True, key="auth_card"):
            mode = st.segmented_control(
                "Account action",
                ["Sign in", "Register"],
                default="Sign in",
                label_visibility="collapsed",
                key="auth_mode_tab",
                width="stretch",
            )

            pending_username = st.session_state.get("pending_registration_username")
            if pending_username:
                pending_user = store.get_by_username(pending_username)
                if pending_user is not None:
                    if pending_user.status == "approved":
                        st.success(f"Account **@{pending_user.username}** has been confirmed! Sign in below.")
                    elif pending_user.status == "rejected":
                        st.error(f"Registration for **@{pending_user.username}** was rejected by the admin.")
                    else:
                        st.info(
                            f"Registration for **@{pending_user.username}** was sent to the Telegram group for confirmation. "
                            "Once the admin taps **✅ Confirm / Approve**, click the button below."
                        )
                        if st.button("Check Telegram confirmation", icon=":material/refresh:", width="stretch"):
                            sync_telegram_approvals(store, settings.telegram_bot_token, settings.telegram_chat_id)
                            refreshed = store.get_by_id(pending_user.id)
                            if refreshed and refreshed.status == "approved":
                                _set_signed_in(refreshed)
                                st.rerun()
                            elif refreshed and refreshed.status == "rejected":
                                st.error("Your registration was rejected by the admin.")
                            else:
                                st.warning("Still waiting for admin confirmation in Telegram.")

            if mode == "Register":
                with st.form("register_form", border=False):
                    full_name = st.text_input("Full name", placeholder="e.g. Sok Dara")
                    username = st.text_input("Username", placeholder="e.g. sokdara")
                    password = st.text_input("Password", type="password", placeholder="At least 6 characters")
                    confirm_password = st.text_input("Confirm password", type="password", placeholder="Repeat password")
                    submitted = st.form_submit_button(
                        "Create account & request Telegram confirmation"
                        if telegram_enabled
                        else "Create account & sign in",
                        type="primary",
                        icon=":material/person_add:",
                        width="stretch",
                    )

                if submitted:
                    if password != confirm_password:
                        st.error("Passwords do not match.")
                    else:
                        try:
                            new_user = store.register(
                                username,
                                full_name,
                                password,
                                status="pending" if telegram_enabled else "approved",
                            )
                            if telegram_enabled:
                                try:
                                    message_id = send_registration_request(
                                        new_user,
                                        settings.telegram_bot_token,
                                        settings.telegram_chat_id,
                                    )
                                    if message_id:
                                        store.set_telegram_message_id(new_user.id, message_id)
                                except TelegramAuthError as exc:
                                    store.delete_user(new_user.id)
                                    st.error(str(exc))
                                    return False
                            else:
                                _set_signed_in(new_user)
                                st.rerun()
                            if telegram_enabled:
                                st.session_state["pending_registration_username"] = new_user.username
                                st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))
            else:
                with st.form("login_form", border=False):
                    login_username = st.text_input("Username", placeholder="Enter your username")
                    login_password = st.text_input("Password", type="password", placeholder="Enter your password")
                    submitted = st.form_submit_button(
                        "Sign in",
                        type="primary",
                        icon=":material/login:",
                        width="stretch",
                    )

                if submitted:
                    if settings.telegram_bot_token and settings.telegram_chat_id:
                        sync_telegram_approvals(store, settings.telegram_bot_token, settings.telegram_chat_id)
                    user = store.authenticate(login_username, login_password)
                    if user is None:
                        st.error("Invalid username or password.")
                    elif user.status == "pending":
                        st.session_state["pending_registration_username"] = user.username
                        st.warning(
                            "Your account is waiting for Telegram confirmation. "
                            "Ask the admin to tap **✅ Confirm / Approve** in the Telegram group, then click **Sign in** again."
                        )
                    elif user.status == "rejected":
                        st.error("Your account registration was rejected by the admin.")
                    else:
                        _set_signed_in(user)
                        st.rerun()

    return False


def render_sidebar_account() -> None:
    user = current_user()
    if user is None:
        return
    st.html(
        '<div class="sidebar-user">'
        f'<div><strong>{escape(user["full_name"])}</strong><small>@{escape(user["username"])}</small></div>'
        '</div>'
    )
    if st.button("Sign out", icon=":material/logout:", width="stretch", key="sidebar_sign_out"):
        sign_out()
        st.rerun()
