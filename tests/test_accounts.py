"""Local account storage and workspace identity use disposable credentials."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.auth import UserManager


class AccountTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "users.json"
        self.accounts = UserManager(self.path)

    def test_registration_and_login_share_one_canonical_name(self):
        for name in ("", "ab", "a" * 21, "not valid", "___"):
            self.assertFalse(self.accounts.register(name, "test-only")[0])
        self.assertFalse(self.accounts.register("Racer", "short")[0])
        self.assertTrue(self.accounts.register(" Racer ", "test-only")[0])
        self.assertFalse(UserManager(self.path).register("RACER", "another-test")[0])
        before = self.path.read_bytes()
        self.assertIsNone(self.accounts.login("racer", "incorrect"))
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(self.accounts.login(" RACER ", "test-only"), "racer")
        self.assertEqual(self.path.read_bytes(), before)
        self.assertNotIn("last_login", json.loads(before)["racer"])

    def test_concurrent_registration_cannot_overwrite_another_writer(self):
        self.accounts.register("first", "test-only")
        before = self.path.read_bytes()
        pending = self.path.with_name("users.json.tmp")
        pending.write_text("other writer")
        self.assertFalse(self.accounts.register("second", "test-only")[0])
        self.assertEqual(pending.read_text(), "other writer")
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(self.accounts.login("first", "test-only"), "first")
        self.assertFalse(self.accounts.login("second", "test-only"))

    def test_preexisting_account_upgrades_only_on_success(self):
        digest = hashlib.sha256(b"test-onlysalt").hexdigest()
        self.path.write_text(json.dumps({"racer": dict(username="racer", salt="salt",
                                                       password_hash=digest, created_at="original")}))
        before = self.path.read_bytes()
        self.assertIsNone(self.accounts.login("racer", "incorrect"))
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(self.accounts.login("racer", "test-only"), "racer")
        row = json.loads(self.path.read_bytes())["racer"]
        self.assertTrue(row["password_hash"].startswith("pbkdf2:600000:"))
        self.assertEqual(row["created_at"], "original")

    def test_failed_save_and_malformed_input_never_replace_accounts(self):
        self.accounts.register("first", "test-only")
        before = self.path.read_bytes()
        with patch.object(Path, "replace", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                self.accounts.register("other", "test-only")
        self.assertEqual(before, self.path.read_bytes())
        self.assertIsNone(self.accounts.login("other", "test-only"))
        self.path.write_text("{")
        with self.assertRaises(json.JSONDecodeError):
            self.accounts.register("other", "test-only")
        self.assertEqual(self.path.read_text(), "{")
