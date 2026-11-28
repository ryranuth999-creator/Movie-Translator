import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import httpx

from core.user_store import UserStore, hash_password, verify_password
from services.telegram_auth_service import (
    TelegramAuthError,
    send_registration_request,
    sync_telegram_approvals,
)


class AuthAndTelegramTests(TestCase):
    def test_user_registration_password_hashing_and_status_transitions(self):
        pw_hash = hash_password("secret123")
        self.assertTrue(verify_password("secret123", pw_hash))
        self.assertFalse(verify_password("wrong", pw_hash))

        with TemporaryDirectory() as tmp:
            store = UserStore(Path(tmp))
            user = store.register("SokDara", "Sok Dara", "secret123")
            self.assertEqual(user.username, "sokdara")
            self.assertEqual(user.status, "pending")

            with self.assertRaises(ValueError):
                store.register("sokdara", "Duplicate", "secret123")
            with self.assertRaises(ValueError):
                store.register("a", "Short User", "secret123")
            with self.assertRaises(ValueError):
                store.register("validuser", "Valid User", "123")

            self.assertIsNone(store.authenticate("sokdara", "wrongpass"))
            found = store.authenticate("sokdara", "secret123")
            self.assertIsNotNone(found)
            self.assertEqual(found.status, "pending")

            approved = store.set_status(user.id, "approved", decided_by="@admin")
            self.assertIsNotNone(approved)
            self.assertEqual(approved.status, "approved")
            self.assertEqual(approved.decided_by, "@admin")

    def test_telegram_send_registration_and_callback_approval_flow(self):
        with TemporaryDirectory() as tmp:
            store = UserStore(Path(tmp))
            user = store.register("dara_user", "Dara <Admin>", "pass1234")
            other = store.register("reject_me", "Reject User", "pass1234")

            calls: list[tuple[str, dict]] = []

            def handler(request: httpx.Request) -> httpx.Response:
                method = request.url.path.rsplit("/", 1)[-1]
                body = json.loads(request.content.decode("utf-8"))
                calls.append((method, body))
                if method == "sendMessage":
                    return httpx.Response(200, json={"ok": True, "result": {"message_id": 77}})
                if method == "getUpdates":
                    return httpx.Response(
                        200,
                        json={
                            "ok": True,
                            "result": [
                                {
                                    "update_id": 1001,
                                    "callback_query": {
                                        "id": "cb-1",
                                        "from": {"username": "group_admin"},
                                        "data": f"approve:{user.id}",
                                        "message": {"message_id": 77, "chat": {"id": -5276886518}},
                                    },
                                },
                                {
                                    "update_id": 1002,
                                    "callback_query": {
                                        "id": "cb-wrong-chat",
                                        "from": {"username": "intruder"},
                                        "data": f"approve:{other.id}",
                                        "message": {"message_id": 88, "chat": {"id": -999999}},
                                    },
                                },
                                {
                                    "update_id": 1003,
                                    "message": {
                                        "message_id": 90,
                                        "chat": {"id": -5276886518},
                                        "from": {"first_name": "Mod"},
                                        "text": "/reject @reject_me",
                                    },
                                },
                            ],
                        },
                    )
                return httpx.Response(200, json={"ok": True, "result": True})

            with httpx.Client(transport=httpx.MockTransport(handler)) as client:
                msg_id = send_registration_request(user, "fake-token", "-5276886518", client=client)
                self.assertEqual(msg_id, 77)
                send_payload = calls[0][1]
                self.assertEqual(send_payload["chat_id"], "-5276886518")
                self.assertIn("Dara &lt;Admin&gt;", send_payload["text"])
                buttons = send_payload["reply_markup"]["inline_keyboard"][0]
                self.assertEqual(buttons[0]["callback_data"], f"approve:{user.id}")
                self.assertEqual(buttons[1]["callback_data"], f"reject:{user.id}")

                count = sync_telegram_approvals(store, "fake-token", "-5276886518", client=client)
                self.assertEqual(count, 2)
                self.assertEqual(store.get_telegram_offset(), 1004)
                self.assertEqual(store.get_by_id(user.id).status, "approved")
                self.assertEqual(store.get_by_id(user.id).decided_by, "@group_admin")
                self.assertEqual(store.get_by_id(other.id).status, "rejected")
                self.assertEqual(store.get_by_id(other.id).decided_by, "Mod")

            methods = [m for m, _ in calls]
            self.assertIn("answerCallbackQuery", methods)
            self.assertIn("editMessageText", methods)

    def test_telegram_error_when_unconfigured(self):
        with TemporaryDirectory() as tmp:
            store = UserStore(Path(tmp))
            user = store.register("testuser", "Test User", "pass1234")
            with self.assertRaises(TelegramAuthError):
                send_registration_request(user, "", "")
