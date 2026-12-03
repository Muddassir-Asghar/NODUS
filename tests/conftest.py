"""Shared pytest setup: CPU only, project root on sys.path."""

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("NODUS_DEVICE", "cpu")
# keep tests independent of any trained artifacts on disk
os.environ.setdefault("NODUS_WEIGHTS", "/nonexistent/best_model.pth")
os.environ.setdefault("NODUS_EMBEDDER", "/nonexistent/embedder.joblib")
# dashboard project workspaces go to a throwaway directory, never data/workspaces
os.environ.setdefault("NODUS_PROJECTS_DIR", tempfile.mkdtemp(prefix="nodus_test_projects_"))

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def pytest_collection_modifyitems(config, items):
    """NODUS_REQUIRE_DOCKER=1: the Docker sandbox tests fail instead of being skipped when Docker
    is unavailable (use it before reporting results, so "all passed" includes the sandbox)."""
    if os.environ.get("NODUS_REQUIRE_DOCKER") != "1":
        return
    for item in items:
        for m in item.iter_markers("skipif"):
            if "Docker is not available" in str(m.kwargs.get("reason", "")) and any(bool(a) for a in m.args):
                raise RuntimeError("NODUS_REQUIRE_DOCKER=1 but Docker is not available "
                                   f"(first affected test: {item.nodeid})")

SAMPLE = '''
import os


class UserManager:
    """Manages users."""

    def __init__(self, db, mailer):
        self.db = db
        self.mailer = mailer

    def create(self, name, email, age, city, phone, country):
        user = {"name": name, "email": email}
        if age > 18:
            user["adult"] = True
        else:
            user["adult"] = False
        for i in range(3):
            if i == 2:
                break
            user["n"] = i
        self.save(user)
        return user

    def save(self, user):
        self.db.insert(user)


def helper(x):
    y = x + 1
    y = y * 2
    return y


def main():
    m = UserManager(None, None)
    return helper(m)
'''
