from __future__ import annotations

from html import escape
import logging
from zoneinfo import ZoneInfo

import httpx

from core.user_store import UserRecord, UserStore


logger = logging.getLogger(__name__)
_TELEGRAM_API = "https://api.telegram.org"


class TelegramAuthError(RuntimeError):
    """Telegram confirmation notification could not be sent."""


def _format_phnom_penh(user: UserRecord) -> str:
    return user.created_at.astimezone(ZoneInfo("Asia/Phnom_Penh")).strftime("%Y-%m-%d %H:%M:%S (ICT)")


def _registration_message_html(user: UserRecord, decision_note: str | None = None) -> str:
    lines = [
        "<b>New Account Registration</b>",
        "App: <b>Khmer Movie Translator</b>",
        f"Full Name: <b>{escape(user.full_name)}</b>",
        f"Username: <code>@{escape(user.username)}</code>",
        f"Registered: {escape(_format_phnom_penh(user))}",
    ]
    if decision_note:
        lines.extend(["", decision_note])
    else:
        lines.extend(["", "Tap a button below to confirm or reject this account:"])
    return "\n".join(lines)


def _actor_label(sender: dict | None) -> str:
    if not isinstance(sender, dict):
        return "Admin"
    username = str(sender.get("username") or "").strip()
    if username:
        return f"@{username}"
    first = str(sender.get("first_name") or "").strip()
    last = str(sender.get("last_name") or "").strip()
    return f"{first} {last}".strip() or "Admin"


def _post_telegram(
    client: httpx.Client,
    bot_token: str,
    method: str,
    payload: dict,
) -> dict:
    url = f"{_TELEGRAM_API}/bot{bot_token}/{method}"
    try:
        response = client.post(url, json=payload)
        data = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise TelegramAuthError("Could not reach Telegram Bot API. Check internet access and bot token.") from exc
    if response.status_code != 200 or not isinstance(data, dict) or not data.get("ok"):
        desc = data.get("description") if isinstance(data, dict) else f"HTTP {response.status_code}"
        raise TelegramAuthError(f"Telegram Bot API rejected the request: {desc}")
    return data


def send_registration_request(
    user: UserRecord,
    bot_token: str,
    chat_id: str,
    *,
    client: httpx.Client | None = None,
) -> int:
    """Send a new user registration confirmation request with Approve/Reject buttons to Telegram."""
    token = bot_token.strip()
    target_chat = str(chat_id).strip()
    if not token or not target_chat:
        raise TelegramAuthError("Telegram bot token and group chat ID are not configured on the server.")

    payload = {
        "chat_id": target_chat,
        "text": _registration_message_html(user),
        "parse_mode": "HTML",
        "reply_markup": {
            "inline_keyboard": [
                [
                    {"text": "✅ Confirm / Approve", "callback_data": f"approve:{user.id}"},
                    {"text": "❌ Reject", "callback_data": f"reject:{user.id}"},
                ]
            ]
        },
    }
    own_client = client is None
    http = client or httpx.Client(timeout=12.0)
    try:
        data = _post_telegram(http, token, "sendMessage", payload)
        result = data.get("result") or {}
        return int(result.get("message_id", 0))
    finally:
        if own_client:
            http.close()


def sync_telegram_approvals(
    store: UserStore,
    bot_token: str,
    chat_id: str,
    *,
    client: httpx.Client | None = None,
) -> int:
    """Poll Telegram getUpdates for Confirm/Reject button clicks or /approve /reject commands."""
    token = bot_token.strip()
    target_chat = str(chat_id).strip()
    if not token or not target_chat:
        return 0

    own_client = client is None
    http = client or httpx.Client(timeout=8.0)
    processed = 0
    try:
        offset = store.get_telegram_offset()
        payload: dict[str, object] = {
            "timeout": 0,
            "limit": 50,
            "allowed_updates": ["callback_query", "message"],
        }
        if offset > 0:
            payload["offset"] = offset
        data = _post_telegram(http, token, "getUpdates", payload)
        updates = data.get("result") or []
        if not isinstance(updates, list) or not updates:
            return 0

        max_update_id = offset - 1
        for update in updates:
            if not isinstance(update, dict):
                continue
            update_id = update.get("update_id")
            if isinstance(update_id, int) and update_id > max_update_id:
                max_update_id = update_id

            callback = update.get("callback_query")
            if isinstance(callback, dict):
                if _handle_callback_query(http, token, target_chat, store, callback):
                    processed += 1
                continue

            message = update.get("message")
            if isinstance(message, dict):
                if _handle_command_message(http, token, target_chat, store, message):
                    processed += 1

        if max_update_id >= offset:
            store.set_telegram_offset(max_update_id + 1)
        return processed
    except TelegramAuthError as exc:
        logger.warning("Could not sync Telegram approvals: %s", exc)
        return processed
    finally:
        if own_client:
            http.close()


def _handle_callback_query(
    http: httpx.Client,
    token: str,
    target_chat: str,
    store: UserStore,
    callback: dict,
) -> bool:
    message = callback.get("message") or {}
    chat = message.get("chat") or {}
    if str(chat.get("id", "")).strip() != target_chat:
        return False

    raw_data = str(callback.get("data") or "").strip()
    action, sep, user_id = raw_data.partition(":")
    if not sep or action not in ("approve", "reject") or not user_id:
        return False

    new_status = "approved" if action == "approve" else "rejected"
    actor = _actor_label(callback.get("from"))
    updated = store.set_status(user_id, new_status, decided_by=actor)
    callback_id = str(callback.get("id") or "")

    if updated is None:
        _safe_post(http, token, "answerCallbackQuery", {"callback_query_id": callback_id, "text": "Account not found."})
        return False

    badge = f"✅ Confirmed by {escape(actor)}" if new_status == "approved" else f"❌ Rejected by {escape(actor)}"
    toast = f"Approved @{updated.username}" if new_status == "approved" else f"Rejected @{updated.username}"
    _safe_post(http, token, "answerCallbackQuery", {"callback_query_id": callback_id, "text": toast})

    message_id = message.get("message_id")
    if isinstance(message_id, int):
        _safe_post(
            http,
            token,
            "editMessageText",
            {
                "chat_id": target_chat,
                "message_id": message_id,
                "text": _registration_message_html(updated, decision_note=badge),
                "parse_mode": "HTML",
            },
        )
    return True


def _handle_command_message(
    http: httpx.Client,
    token: str,
    target_chat: str,
    store: UserStore,
    message: dict,
) -> bool:
    chat = message.get("chat") or {}
    if str(chat.get("id", "")).strip() != target_chat:
        return False
    text = str(message.get("text") or "").strip()
    if not text.startswith(("/approve", "/reject")):
        return False
    parts = text.split(maxsplit=1)
    if len(parts) < 2:
        return False
    cmd = parts[0].split("@", 1)[0].lower()
    target_username = parts[1].strip().lstrip("@")
    user = store.get_by_username(target_username)
    if user is None:
        return False
    new_status = "approved" if cmd == "/approve" else "rejected"
    actor = _actor_label(message.get("from"))
    updated = store.set_status(user.id, new_status, decided_by=actor)
    if updated is None:
        return False
    reply_text = (
        f"✅ Account <code>@{escape(updated.username)}</code> confirmed by {escape(actor)}."
        if new_status == "approved"
        else f"❌ Account <code>@{escape(updated.username)}</code> rejected by {escape(actor)}."
    )
    _safe_post(http, token, "sendMessage", {"chat_id": target_chat, "text": reply_text, "parse_mode": "HTML"})
    return True


def _safe_post(http: httpx.Client, token: str, method: str, payload: dict) -> None:
    try:
        _post_telegram(http, token, method, payload)
    except TelegramAuthError:
        pass
