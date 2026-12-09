"""Offline checks and causal-label encoding for the pinned cabin Qwen3 family."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

SOURCE_MANIFEST = Path(__file__).with_name("qwen3_cabin_sources.json")
IGNORE_LABEL = -100
_EMPTY_THINK_PREFILL = "<think>\n\n</think>\n\n"
_CONTROL_TOKENS = ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>")
_CABIN_ROLES = {"primary_teacher", "local_dev_teacher", "primary_student", "fallback_student"}
_SNAPSHOT_FILES = (
    "LICENSE", "config.json", "generation_config.json", "tokenizer.json",
    "tokenizer_config.json", "vocab.json", "merges.txt",
)


class _TokenizerPin(TypedDict):
    sha256: str


class _SourcePin(TypedDict):
    role: str
    repo_id: str
    revision: str
    tokenizer: _TokenizerPin
    snapshot_file_sha256: dict[str, str]


@dataclass(frozen=True)
class TokenizerFixture:
    id: str
    messages: Sequence[Mapping[str, str]]
    answer: str
    pad_to: int | None = None


@dataclass(frozen=True)
class ResponseEncoding:
    """Sequence labels for HF and already shifted labels for custom logit losses."""

    prompt_ids: tuple[int, ...]
    response_ids: tuple[int, ...]
    input_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]
    labels: tuple[int, ...]
    next_token_labels: tuple[int, ...]
    prompt_sha256: str
    thinking_prompt_sha256: str
    completed_chat_matches: bool


def _json_digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256(encoded.encode("utf-8")).hexdigest()


def _encode(tokenizer: PreTrainedTokenizerBase, text: str) -> tuple[int, ...]:
    return tuple(tokenizer.encode(text, add_special_tokens=False))


@dataclass(frozen=True)
class PinnedQwenTokenizer:
    tokenizer: PreTrainedTokenizerBase
    chat_template: str
    model_vocab_size: int
    metadata: dict[str, object]

    def _render_prompts(self, messages: Sequence[Mapping[str, str]]) -> tuple[str, str]:
        if not messages or messages[-1].get("role") != "user":
            raise ValueError("Qwen response encoding needs a final user message")

        rendered: dict[bool, str] = {}
        for thinking in (False, True):
            rendered[thinking] = self.tokenizer.apply_chat_template(
                list(messages),
                chat_template=self.chat_template,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=thinking,
            )
        prompt_text = rendered[False]
        thinking_prompt = rendered[True]
        if prompt_text != thinking_prompt + _EMPTY_THINK_PREFILL:
            raise ValueError("Non-thinking prefill differs from the expected empty Qwen3 thought")
        return prompt_text, thinking_prompt

    def encode_prompt(self, messages: Sequence[Mapping[str, str]]) -> tuple[int, ...]:
        """Encode the non-thinking generation prefill without adding BOS or EOS."""
        prompt_text, _ = self._render_prompts(messages)
        return _encode(self.tokenizer, prompt_text)

    def encode_response(
        self, messages: Sequence[Mapping[str, str]], answer: str, *, pad_to: int | None = None
    ) -> ResponseEncoding:
        """Append the answer to the exact generation prefill and supervise EOS."""
        if not answer.strip():
            raise ValueError("Qwen response encoding needs a nonempty answer")

        prompt_text, thinking_prompt = self._render_prompts(messages)
        prompt_ids = _encode(self.tokenizer, prompt_text)
        body_ids = _encode(self.tokenizer, answer)
        eos_id = self.tokenizer.eos_token_id
        pad_id = self.tokenizer.pad_token_id
        if eos_id is None or pad_id is None or not prompt_ids or not body_ids:
            raise ValueError("Missing Qwen prompt, response, EOS or padding IDs")
        control_ids = set(self.tokenizer.all_special_ids)
        control_ids.update(self.tokenizer.convert_tokens_to_ids(list(_CONTROL_TOKENS)))
        if control_ids.intersection(body_ids):
            raise ValueError("Response contains a control token or thought span")
        response_ids = body_ids + (eos_id,)
        unpadded_ids = prompt_ids + response_ids
        combined_ids = _encode(self.tokenizer, prompt_text + answer + self.tokenizer.eos_token)
        if unpadded_ids != combined_ids:
            raise ValueError("Tokenization crosses the audited Qwen prompt/response boundary")

        completed_chat = self.tokenizer.apply_chat_template(
            [*messages, {"role": "assistant", "content": answer}],
            chat_template=self.chat_template,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        completed_chat_matches = _encode(self.tokenizer, completed_chat) == unpadded_ids
        length = len(unpadded_ids)
        if pad_to is not None and (type(pad_to) is not int or pad_to < length):
            raise ValueError("Right padding target must be an integer at least the sequence length")
        padding = 0 if pad_to is None else pad_to - length
        labels = (IGNORE_LABEL,) * len(prompt_ids) + response_ids + (IGNORE_LABEL,) * padding

        return ResponseEncoding(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            input_ids=unpadded_ids + (pad_id,) * padding,
            attention_mask=(1,) * length + (0,) * padding,
            labels=labels,
            next_token_labels=labels[1:] + (IGNORE_LABEL,),
            prompt_sha256=sha256(prompt_text.encode("utf-8")).hexdigest(),
            thinking_prompt_sha256=sha256(thinking_prompt.encode("utf-8")).hexdigest(),
            completed_chat_matches=completed_chat_matches,
        )


def _load_pinned(input_root: Path, source: _SourcePin) -> PinnedQwenTokenizer:
    role = source["role"]
    tokenizer_source = source["tokenizer"]
    local_dir = input_root / role
    file_pins = source["snapshot_file_sha256"]
    if set(file_pins) != set(_SNAPSHOT_FILES):
        raise ValueError(f"{role} source manifest must pin all required snapshot files")
    if file_pins["tokenizer.json"] != tokenizer_source["sha256"]:
        raise ValueError(f"{role} tokenizer.json snapshot pin differs from its publisher pin")
    files = {}
    for filename in _SNAPSHOT_FILES:
        payload = (local_dir / filename).read_bytes()
        if sha256(payload).hexdigest() != file_pins[filename]:
            raise ValueError(f"{role} {filename} SHA-256 differs from its snapshot pin")
        files[filename] = payload

    tokenizer_config = json.loads(files["tokenizer_config.json"])
    model_config = json.loads(files["config.json"])
    generation_config = json.loads(files["generation_config.json"])
    template = tokenizer_config.get("chat_template")
    vocab_size = model_config.get("vocab_size")
    if model_config.get("model_type") != "qwen3" or type(vocab_size) is not int or vocab_size <= 0:
        raise ValueError(f"{role} model config does not declare a Qwen3 vocabulary")
    if not isinstance(template, str) or not template:
        raise ValueError(f"{role} tokenizer config does not declare the Qwen3 chat template")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        local_dir, local_files_only=True, trust_remote_code=False, use_fast=True
    )
    if not tokenizer.is_fast or tokenizer.chat_template != template:
        raise ValueError(f"{role} loaded tokenizer or template differs from pinned local config")
    vocab = tokenizer.get_vocab()
    added_vocab = tokenizer.get_added_vocab()
    tokenizer_json = json.loads(files["tokenizer.json"])
    pinned_added_vocab = {entry["content"]: entry["id"] for entry in tokenizer_json["added_tokens"]}
    if vocab != (tokenizer_json["model"]["vocab"] | pinned_added_vocab) or added_vocab != pinned_added_vocab:
        raise ValueError(f"{role} loaded vocabulary differs from pinned tokenizer.json")
    if not vocab or max(vocab.values()) >= vocab_size or min(vocab.values()) < 0:
        raise ValueError(f"{role} vocabulary entries exceed the model logit domain")

    control_ids = {token: vocab.get(token) for token in _CONTROL_TOKENS}
    for token, token_id in control_ids.items():
        if token_id is None or _encode(tokenizer, token) != (token_id,):
            raise ValueError(f"{role} does not encode {token} as its expected single token")
    if tokenizer.eos_token_id != control_ids["<|im_end|>"]:
        raise ValueError(f"{role} has an unexpected tokenizer EOS ID")
    if tokenizer.pad_token_id != control_ids["<|endoftext|>"]:
        raise ValueError(f"{role} has an unexpected tokenizer padding ID")

    model_special_ids = {
        key: model_config.get(key) for key in ("bos_token_id", "eos_token_id", "pad_token_id")
    }
    if model_special_ids["eos_token_id"] != tokenizer.eos_token_id:
        raise ValueError(f"{role} model and tokenizer disagree on the EOS ID")
    if model_special_ids["pad_token_id"] not in (None, tokenizer.pad_token_id):
        raise ValueError(f"{role} model and tokenizer disagree on the padding ID")
    bos_id = model_special_ids["bos_token_id"]
    if bos_id not in (None, tokenizer.bos_token_id, control_ids["<|endoftext|>"]):
        raise ValueError(f"{role} model has an unexpected BOS ID")
    generation_special_ids = {key: generation_config.get(key) for key in model_special_ids}
    if generation_special_ids != {
        "bos_token_id": bos_id,
        "eos_token_id": [tokenizer.eos_token_id, tokenizer.pad_token_id],
        "pad_token_id": tokenizer.pad_token_id,
    }:
        raise ValueError(f"{role} generation config has unexpected BOS, EOS or padding IDs")

    metadata = {
        "repo_id": source["repo_id"],
        "revision": source["revision"],
        "tokenizer_sha256": file_pins["tokenizer.json"],
        "tokenizer_config_sha256": file_pins["tokenizer_config.json"],
        "model_config_sha256": file_pins["config.json"],
        "snapshot_file_sha256": file_pins,
        "chat_template_sha256": sha256(template.encode("utf-8")).hexdigest(),
        "vocabulary_sha256": _json_digest(vocab),
        "added_vocabulary_sha256": _json_digest(added_vocab),
        "model_vocab_size": vocab_size,
        "tokenizer_vocab_size": len(vocab),
        "model_special_ids": model_special_ids,
        "generation_special_ids": generation_special_ids,
        "tokenizer_special_ids": {
            "bos_token_id": tokenizer.bos_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.pad_token_id,
            "all_special_ids": sorted(tokenizer.all_special_ids),
            "control_ids": control_ids,
        },
    }
    return PinnedQwenTokenizer(tokenizer, template, vocab_size, metadata)


def _sources() -> list[_SourcePin]:
    manifest = json.loads(SOURCE_MANIFEST.read_bytes())
    sources = manifest["models"]
    if (
        manifest.get("schema_version") != 1
        or len(sources) != len(_CABIN_ROLES)
        or {source["role"] for source in sources} != _CABIN_ROLES
    ):
        raise ValueError("Source manifest must pin all four cabin roles exactly once")
    return sources


def load_pinned_tokenizer(input_root: Path, role: str) -> PinnedQwenTokenizer:
    """Load tokenizer metadata only from the local directory for a known role."""
    for source in _sources():
        if source["role"] == role:
            return _load_pinned(input_root, source)
    raise ValueError(f"Unrecognized pinned Qwen role: {role!r}")


def verify_cabin_tokenizers(
    input_root: Path, fixtures: Iterable[TokenizerFixture]
) -> dict[str, object]:
    """Compare pinned local model/tokenizer layouts and fixture IDs across roles."""
    fixtures = tuple(fixtures)
    if not fixtures or len({fixture.id for fixture in fixtures}) != len(fixtures):
        raise ValueError("Provide at least one fixture, with unique fixture IDs")

    baseline: tuple[
        dict[str, int], dict[str, int], tuple[object, ...], dict[str, ResponseEncoding]
    ] | None = None
    roles: dict[str, object] = {}
    compatibility_fields = (
        "model_vocab_size", "model_special_ids", "generation_special_ids", "tokenizer_special_ids"
    )
    for source in _sources():
        role = source["role"]
        loaded = _load_pinned(input_root, source)
        encoded = {
            fixture.id: loaded.encode_response(
                fixture.messages, fixture.answer, pad_to=fixture.pad_to
            )
            for fixture in fixtures
        }
        current = (
            loaded.tokenizer.get_vocab(),
            loaded.tokenizer.get_added_vocab(),
            tuple(loaded.metadata[key] for key in compatibility_fields),
            encoded,
        )
        if baseline is None:
            baseline = current
        else:
            for name, actual, expected in zip(
                ("vocabulary", "added vocabulary", "logit layout", "fixture encodings"),
                current,
                baseline,
                strict=True,
            ):
                if actual != expected:
                    raise ValueError(f"{role} differs from the baseline Qwen {name}")
        roles[role] = {
            **loaded.metadata,
            "fixtures": {
                fixture_id: {**asdict(result), "encoding_sha256": _json_digest(asdict(result))}
                for fixture_id, result in encoded.items()
            },
        }

    return {
        "schema_version": 1,
        "source_manifest_sha256": sha256(SOURCE_MANIFEST.read_bytes()).hexdigest(),
        "transformers_version": version("transformers"),
        "tokenizers_version": version("tokenizers"),
        "non_thinking_prefill": _EMPTY_THINK_PREFILL,
        "mask_ignore_label": IGNORE_LABEL,
        "boundary": "Generation prefill plus response and EOS, with joint and segmented IDs equal",
        "roles": roles,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    fixtures = [TokenizerFixture(**record) for record in json.loads(args.fixtures.read_bytes())]
    evidence = verify_cabin_tokenizers(args.input_root, fixtures)
    report = json.dumps(evidence, indent=2) + "\n"
    if args.output is None:
        print(report, end="")
    else:
        with args.output.open("x", encoding="utf-8") as output:
            output.write(report)


if __name__ == "__main__":
    main()
