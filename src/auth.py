"""Local web accounts. Desktop libraries do not use this store."""

import hashlib
import json
import secrets
from datetime import datetime
from pathlib import Path


def _password_hash(password, salt, iterations=600_000):
    digest = hashlib.pbkdf2_hmac('sha256', password.encode(), salt.encode(), iterations)
    return f'pbkdf2:{iterations}:{digest.hex()}'


class UserManager:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def _read(self):
        try:
            return json.loads(self.path.read_text(encoding='utf-8'))
        except FileNotFoundError:
            return {}

    def _store(self, username, account, previous=None):
        """Serialize CLI registration and first-login upgrades across processes."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_name(self.path.name + '.tmp')
        try:
            output = temp.open('x', encoding='utf-8')
        except FileExistsError:
            return False
        try:
            with output:
                users = self._read()
                current = users.get(username) == previous
                if current:
                    users[username] = account
                    json.dump(users, output, indent=2)
            if not current:
                temp.unlink()
                return False
            temp.replace(self.path)
            return True
        except BaseException:
            temp.unlink(missing_ok=True)
            raise

    def register(self, username: str, password: str) -> tuple[bool, str]:
        username = username.strip().lower()
        if not 3 <= len(username) <= 20 or not username.replace('_', '').isalnum():
            return False, 'Use 3 to 20 letters, numbers or underscores.'
        if len(password) < 8:
            return False, 'Password must be at least 8 characters'
        if username in self._read():
            return False, 'Username already taken'

        salt = secrets.token_hex(16)
        account = dict(username=username, salt=salt, password_hash=_password_hash(password, salt),
                       created_at=datetime.now().isoformat())
        if not self._store(username, account):
            return False, 'Account store changed or busy. Try again.'
        return True, f"User '{username}' registered successfully!"

    def login(self, username: str, password: str) -> str | None:
        """Return the registered workspace key, never the spelling sent by the client."""
        username = username.strip().lower()
        try:
            users = self._read()
        except json.JSONDecodeError:
            return None
        user = users.get(username)
        if not password or not user or user['username'] != username:
            return None

        salt, stored = user['salt'], user['password_hash']
        legacy = not stored.startswith('pbkdf2:')
        if legacy:
            # Account credentials survive experimental library resets.
            expected = hashlib.sha256((password + salt).encode()).hexdigest()
        else:
            iterations = int(stored.split(':', 2)[1])
            expected = _password_hash(password, salt, iterations)
        if not secrets.compare_digest(stored, expected):
            return None
        if legacy:
            upgraded = dict(user, password_hash=_password_hash(password, salt))
            if not self._store(username, upgraded, user):
                return None
        return username
