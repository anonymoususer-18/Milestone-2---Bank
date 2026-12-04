"""Prompt templates are versioned YAML assets in /prompts (not hard-coded in functions).

prompts/<name>/<version>.yaml:
    id, version, description, changelog, params {temperature, top_p, max_tokens},
    response_format (json_object | text), system, few_shot [{user, assistant}], user_template (${...} placeholders)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from string import Template

import yaml

from .config import settings


@dataclass(frozen=True)
class PromptTemplate:
    id: str
    version: str
    description: str
    system: str
    user_template: str
    params: dict = field(default_factory=dict)
    response_format: str = "text"
    few_shot: tuple = ()

    @property
    def ref(self) -> str:
        return f"{self.id}@{self.version}"

    def render(self, **values: str) -> list[dict]:
        messages = [{"role": "system", "content": self.system.strip()}]
        for ex in self.few_shot:
            messages.append({"role": "user", "content": ex["user"].strip()})
            assistant = ex["assistant"]
            if not isinstance(assistant, str):
                assistant = json.dumps(assistant, ensure_ascii=False)
            messages.append({"role": "assistant", "content": assistant.strip()})
        messages.append({"role": "user", "content": Template(self.user_template).substitute(**values).strip()})
        return messages

    def openai_response_format(self) -> dict | None:
        return {"type": "json_object"} if self.response_format == "json_object" else None


@lru_cache(maxsize=64)
def load(name: str, version: str, base: Path | None = None) -> PromptTemplate:
    root = base or settings.prompts_dir
    path = root / name / f"{version}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"prompt template not found: {name}@{version}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data.get("id") != name or str(data.get("version")) != version:
        raise ValueError(f"template header mismatch in {path}")
    return PromptTemplate(id=data["id"], version=str(data["version"]), description=data.get("description", ""),
                          system=data["system"], user_template=data["user_template"], params=data.get("params", {}),
                          response_format=data.get("response_format", "text"),
                          few_shot=tuple(data.get("few_shot") or ()))


def catalogue(base: Path | None = None) -> list[dict]:
    root = base or settings.prompts_dir
    out = []
    for f in sorted(root.glob("*/*.yaml")):
        d = yaml.safe_load(f.read_text(encoding="utf-8"))
        out.append({"id": d["id"], "version": str(d["version"]), "description": d.get("description", ""),
                    "params": d.get("params", {}), "few_shot_examples": len(d.get("few_shot") or []),
                    "response_format": d.get("response_format", "text"), "changelog": d.get("changelog", "")})
    return out
