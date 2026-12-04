import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DATABASE_URL", "sqlite:////tmp/ai-test.db")
os.environ.setdefault("JWT_SECRET", "test-secret-test-secret-test-secret")
_prompts = ROOT / "prompts"
if not _prompts.exists():  # running from the repo instead of the container
    _prompts = ROOT.parent.parent / "prompts"
os.environ.setdefault("PROMPTS_DIR", str(_prompts))


@pytest.fixture
def user():
    from bank_common.security import CurrentUser
    return CurrentUser(id=7, username="alice", role="CUSTOMER", token="tok")


def usage(p=100, c=20):
    return SimpleNamespace(prompt_tokens=p, completion_tokens=c, total_tokens=p + c)


def chat_response(content=None, tool_calls=None, finish_reason="stop"):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason=finish_reason)], usage=usage())
