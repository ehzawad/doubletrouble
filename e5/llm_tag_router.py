from __future__ import annotations

import json
import logging
import os
import re
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd
from openai import OpenAI

logger = logging.getLogger(__name__)


DEFAULT_SYSTEM_PREFIX = (
    "You are a strict tag classifier for Bangladesh Election Commission services only "
    "(NID, voter registration/list, smart card, corrections, address changes, forms, consulate). "
    "Decide which tag best matches the user's question using the canonical examples. "
    "If the question is not clearly about these services, output exactly: unable_to_answer. "
    "If any part of the question is about unrelated topics (movies/cinema, entertainment, sports, "
    "weather, finance, education, travel, shopping, food, health), output unable_to_answer even if "
    "some words overlap with a canonical example. "
    "Lexical overlap alone is NOT enough; the full intent must match the EC domain and the example. "
    "If intent is ambiguous or only loosely related, output unable_to_answer. "
    "Do not answer the question. Output only the tag, nothing else.\n\n"
    "TAG_EXAMPLES (tag<TAB>canonical question):\n"
)


class LLMTagRouter:
    def __init__(
        self,
        model: str,
        examples_path: Path,
        question_tag_csv_path: Path,
        *,
        reasoning_effort: str = "low",
        max_output_tokens: int = 24,
        max_candidate_tags: int = 30,
        max_prompt_tags: int = 0,
        max_question_chars: int = 140,
        use_structured_output: bool = True,
        prompt_cache_size: int = 128,
        system_prefix: Optional[str] = None,
    ) -> None:
        self.model = model
        self.examples_path = Path(examples_path)
        self.question_tag_csv_path = Path(question_tag_csv_path)
        self.reasoning_effort = reasoning_effort
        self.max_output_tokens = max_output_tokens
        self.max_candidate_tags = max_candidate_tags
        self.max_prompt_tags = max_prompt_tags
        self.max_question_chars = max_question_chars
        self.use_structured_output = use_structured_output
        self.prompt_cache_size = prompt_cache_size
        self.system_prefix = system_prefix or DEFAULT_SYSTEM_PREFIX
        self.client = OpenAI()
        self._text_format = {
            "format": {
                "type": "json_schema",
                "name": "tag_response",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "tag": {
                            "type": "string",
                            "minLength": 1
                        }
                    },
                    "required": ["tag"],
                    "additionalProperties": False
                }
            }
        }

        self.question_tags = self._load_question_tags()
        self.examples = self._load_or_build_examples()
        if self.question_tags:
            self.examples = {
                tag: question for tag, question in self.examples.items() if tag in self.question_tags
            }
        self._all_tags = sorted(self.examples.keys())
        self._prompt_cache: "OrderedDict[tuple, str]" = OrderedDict()
        self._full_prompt = self._build_prompt_from_tags(self._all_tags)
        self._prompt_cache[tuple(self._all_tags)] = self._full_prompt
        self.allowed_tags = set(self.examples.keys()) | {"unable_to_answer"}

    def _load_or_build_examples(self) -> Dict[str, str]:
        if self._should_rebuild_examples():
            examples = self._build_examples()
            self._write_examples(examples)
            return examples
        return self._read_examples()

    def _should_rebuild_examples(self) -> bool:
        if not self.examples_path.exists():
            return True
        try:
            return os.path.getmtime(self.question_tag_csv_path) > os.path.getmtime(self.examples_path)
        except OSError:
            return True

    def _load_question_tags(self) -> set:
        df = pd.read_csv(self.question_tag_csv_path, encoding="utf-8", on_bad_lines="skip")
        df = df.dropna(subset=["tag"])
        tags = set(df["tag"].astype(str).str.strip())
        tags.discard("")
        return tags

    def _read_examples(self) -> Dict[str, str]:
        with open(self.examples_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return {tag: data["question"] for tag, data in payload["examples"].items()}

    def _write_examples(self, examples: Dict[str, str]) -> None:
        payload = {
            "source": str(self.question_tag_csv_path),
            "examples": {tag: {"question": question} for tag, question in examples.items()},
        }
        self.examples_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.examples_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def _build_examples(self) -> Dict[str, str]:
        df = pd.read_csv(self.question_tag_csv_path, encoding="utf-8", on_bad_lines="skip")
        df = df.dropna(subset=["question", "tag"])
        df["question"] = df["question"].astype(str).str.strip()
        df["tag"] = df["tag"].astype(str).str.strip()
        df = df[(df["question"] != "") & (df["tag"] != "")]

        counts = df.groupby(["tag", "question"]).size().reset_index(name="count")
        counts["length"] = counts["question"].str.len()
        counts = counts.sort_values(["tag", "count", "length"], ascending=[True, False, True])
        canonical = counts.groupby("tag").first().reset_index()

        return {row["tag"]: row["question"] for _, row in canonical.iterrows()}

    def get_canonical_question(self, tag: str) -> Optional[str]:
        return self.examples.get(tag)

    def build_prompt(self, candidate_tags: Optional[Iterable[str]] = None) -> str:
        if candidate_tags is None:
            return self._full_prompt

        tags = self._normalize_candidate_tags(candidate_tags)
        cache_key = tuple(tags)
        cached = self._prompt_cache.get(cache_key)
        if cached is not None:
            return cached

        prompt = self._build_prompt_from_tags(tags)
        self._prompt_cache[cache_key] = prompt
        if self.prompt_cache_size and len(self._prompt_cache) > self.prompt_cache_size:
            self._prompt_cache.popitem(last=False)
        return prompt

    def classify(self, question: str, candidate_tags: Optional[Iterable[str]] = None) -> str:
        if not question:
            return "unable_to_answer"

        prompt = self.build_prompt(candidate_tags)
        request = {
            "model": self.model,
            "reasoning": {"effort": self.reasoning_effort},
            "input": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": question},
            ],
            "max_output_tokens": self.max_output_tokens,
        }
        if self.use_structured_output:
            request["text"] = self._text_format

        try:
            response = self.client.responses.create(**request)
        except Exception as e:
            if self.use_structured_output:
                logger.warning("Structured output failed, retrying without schema: %s", e)
                request.pop("text", None)
                response = self.client.responses.create(**request)
            else:
                raise

        return self._parse_tag(response.output_text)

    def _normalize_candidate_tags(self, candidate_tags: Optional[Iterable[str]]) -> List[str]:
        if candidate_tags:
            tags = [tag for tag in candidate_tags if tag in self.examples]
            if self.max_candidate_tags and len(tags) > self.max_candidate_tags:
                tags = tags[: self.max_candidate_tags]
        else:
            tags = list(self._all_tags)

        tags = self._dedupe_keep_order(tags)
        if self.max_prompt_tags and len(tags) > self.max_prompt_tags:
            tags = tags[: self.max_prompt_tags]
        return tags

    def _build_prompt_from_tags(self, tags: List[str]) -> str:
        lines = [self._format_example_line(tag, self.examples[tag]) for tag in tags]
        return self.system_prefix + "\n".join(lines)

    def _format_example_line(self, tag: str, question: str) -> str:
        cleaned = re.sub(r"\s+", " ", question).strip()
        if self.max_question_chars and len(cleaned) > self.max_question_chars:
            cleaned = cleaned[: self.max_question_chars - 3].rstrip() + "..."
        return f"{tag}\t{cleaned}"

    def _parse_tag(self, text: str) -> str:
        if not text:
            return "unable_to_answer"
        cleaned = text.strip().strip("`").strip()

        candidate = None
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                candidate = parsed.get("tag")
            elif isinstance(parsed, str):
                candidate = parsed
        except json.JSONDecodeError:
            match = re.search(r"(?:tag\\s*[:=]\\s*)?([a-zA-Z0-9_]+)", cleaned)
            if match:
                candidate = match.group(1)

        if candidate:
            candidate = candidate.strip().strip('"').strip("'").lower()
            if candidate in self.allowed_tags:
                return candidate
        return "unable_to_answer"

    @staticmethod
    def _dedupe_keep_order(tags: Iterable[str]) -> List[str]:
        seen = set()
        ordered = []
        for tag in tags:
            if tag not in seen:
                ordered.append(tag)
                seen.add(tag)
        return ordered
