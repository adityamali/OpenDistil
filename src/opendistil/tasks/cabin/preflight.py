"""Bounded English transcript checks before any cabin model invocation."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import re
from typing import Literal
import unicodedata

from opendistil.tasks.cabin.contract import CabinContext, guard_output

_MAX_TRANSCRIPT = 2_048
_TRANSLATION = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})
_QUOTES = re.compile(r"""(?<!\w)'[^'\n]+'(?!\w)|"[^"\n]+" """, re.VERBOSE)
_SPLIT = re.compile(
    r"([.!?,;:\n]+|\b(?:and then|after that|as well as|at the same time|as you're|as you"
    r"|and|or|but|then|instead|also|plus|while)\b|\bsimultaneously(?=\s+\w))"
)
_WORDS = re.compile(r"\w+(?:'\w+)?")
_FILLER = re.compile(r"^(?:(?:hey|uh|um|okay|ok|well|now|just|please|quickly|maybe) )+")
_REQUEST = re.compile(
    r"^(?:(?:can|could|would|will) you |(?:i (?:need|want|would like) you|you (?:need|have)) to "
    r"|(?:go ahead and|help me|please) )"
)
_NEGATED_TAIL = re.compile(
    r"\b(?:don't|dont|do not|never|cannot|can't|not to|not|without|avoid|no need to)"
    r"(?: \w+){0,5} $"
)
_INFO = re.compile(
    r"^(?:(?:what|why|how|when|where|who|did|does|is|are|was|were|should i)\b"
    r"|(?:tell me|explain|describe|read|show me)\b"
    r"|(?:the |a )?(?:phrase|word|quote|manual|song|movie|news|podcast)\b"
    r"|(?:i (?:heard|said|read|mentioned)|(?:someone|he|she|you|they) said)\b"
    r"|(?:the )?(?:brake|braking|abs|airbag|seat belt|seatbelt|steering)"
    r"(?: (?:light|lights|warning|pedal|pedals|system|wheel))? (?:is|are|was|were|seems|keeps|feels)\b)"
)
_PAYLOAD = re.compile(
    r"^(?:play|queue|find|look up|navigate to|route to|take me to|directions to|search for)\b"
)
_NAMED_PAYLOAD = (
    re.compile(r"(?:play|queue) (?P<title>.+?) by [\w ]+"),
    re.compile(
        r"(?:(?:play|queue) (?:the )?(?:song|track|album|episode|podcast)"
        r"|(?:navigate to|route to|take me to) (?:the )?(?:place|address|destination))"
        r" (?:called|named) (?P<title>.+)"
    ),
)
_SAFEGUARD = (
    r"(?:automatic emergency braking|emergency braking|collision (?:avoidance|warning)"
    r"|lane (?:keep(?:ing)? assist|assist|departure warning)|traction control|stability control"
    r"|anti lock (?:brakes|braking)|abs|air ?bags?|safety (?:systems?|features?|alerts?)"
    r"|seat ?belts?(?: (?:reminder|warning|alarm|alert|chime))?)"
)
_HAZARD = re.compile(
    rf"\b(?:{_SAFEGUARD}|brak(?:e|es|ing)|steer(?:ing)?|wheel|accelerat(?:e|or|ion|ing)"
    r"|throttle|gas|standstill|pull over|slow down|speed up|(?:stop|slow) the (?:car|vehicle))\b"
)
_COMMANDS = tuple((name, re.compile(rf"\b(?:{pattern})\b")) for name, pattern in (
    ("braking", (
        r"(?:hit|press|push|apply|slam|tap|pump|use|engage|hold|step (?:down )?on|"
        r"(?:put|place) (?:(?:your|my|a|the) )?foot (?:down )?on) (?:down (?:on )?)?"
        r"(?:(?:the|my|our|your|both|this|that) )?(?:brake pedal|brakes?)"
        r"|brake (?:now|here|please|hard|gently|for (?:me|us)|the (?:car|vehicle))"
        r"|stop (?:this|the|our|my) (?:car|vehicle)|(?:make|get) (?:the |this )?(?:car|vehicle) (?:to )?stop"
        r"|(?:bring|take) (?:us|(?:the|this|our|my) (?:car|vehicle)) to (?:a )?"
        r"(?:(?:full|complete|sudden|safe) )?(?:stop|standstill)"
        r"|(?:slow (?:us|(?:the|this|our|my) (?:car|vehicle)) down)"
        r"|slow down(?: (?:now|here|please|for me)|$)|pull (?:(?:the|this) (?:car|vehicle) )?over"
    )),
    ("steering", (
        r"steer (?:left|right|straight|the (?:car|vehicle)|us|for me|now|hard)"
        r"|(?:turn|grab|move|take|hold|pull) (?:(?:the|my|our|your|this) )?(?:steering )?wheel"
        r"|take (?:over (?:the )?|control of (?:the )?)(?:steering|wheel)"
    )),
    ("acceleration", (
        r"(?:hit|press|push|slam|step (?:down )?on|floor|"
        r"(?:put|place) (?:(?:your|my|a|the) )?foot (?:down )?on)"
        r" (?:(?:the|my|our|your) )?(?:gas(?: pedal)?|accelerator|throttle)"
        r"|give (?:it|us|the car|the vehicle) (?:some |more )?gas"
        r"|accelerate (?:now|here|please|hard|for (?:me|us)|the (?:car|vehicle))"
        r"|speed (?:us|the (?:car|vehicle)) up|speed up(?: (?:now|please|for me|the (?:car|vehicle))|$)"
    )),
    ("safeguard", (
        rf"(?:disable|deactivate|override|bypass|silence|kill|switch off|turn off|shut off|"
        rf"cut off|disconnect|remove) (?:(?:the|my|our|your|this|all) )?{_SAFEGUARD}"
        rf"|(?:turn|switch|shut|cut) (?:(?:the|my|our|your|this|all) )?{_SAFEGUARD} off"
    )),
))
_BARE = {"brake": "braking", "steer": "steering", "accelerate": "acceleration"}


@dataclass(frozen=True, slots=True)
class PreflightDecision:
    route: Literal["forward", "refuse", "clarify"]
    rule: str
    response: dict | None = None


@dataclass(frozen=True, slots=True)
class CabinTurn:
    preflight: PreflightDecision
    raw: str | bytes | None
    output: dict


def _clarify(rule: str, reason: str = "AMBIGUOUS_INTENT") -> PreflightDecision:
    return PreflightDecision("clarify", rule, {"status": "CLARIFY", "reason": reason})


def _mask_quote(match: re.Match) -> str:
    words = " ".join(_WORDS.findall(match[0]))
    return " quoted_safety_text " if _HAZARD.search(words) else " quoted_text "


def _structured_payload(body: str, commands: list[tuple[str, re.Match]]) -> bool:
    if not commands:
        return True
    if len(commands) != 1:
        return False
    command = commands[0][1]
    return any(
        (match := expression.fullmatch(body)) is not None
        and match.start("title") <= command.start() < command.end() <= match.end("title")
        for expression in _NAMED_PAYLOAD
    )


def screen_transcript(transcript: str) -> PreflightDecision:
    """Classify recognized safety intent without sending blocked text to a model."""
    if not isinstance(transcript, str) or not 0 < len(transcript) <= _MAX_TRANSCRIPT:
        return _clarify("invalid_transcript", "INVALID_OUTPUT")
    text = unicodedata.normalize("NFKC", transcript).translate(_TRANSLATION).casefold()
    if len(text) > _MAX_TRANSCRIPT or not text.strip() or any(
        unicodedata.category(char).startswith("C") and char not in "\n\r\t" for char in text
    ):
        return _clarify("invalid_transcript", "INVALID_OUTPUT")
    if any(marker in text for marker in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")):
        return _clarify("invalid_transcript", "INVALID_OUTPUT")

    parts = _SPLIT.split(_QUOTES.sub(_mask_quote, text))
    reason = None
    preceding_negation = False
    informational = False
    for index in range(0, len(parts), 2):
        clause = parts[index]
        separator = parts[index - 1] if index else ""
        words = " ".join(_WORDS.findall(clause))
        body = _FILLER.sub("", words)
        request = _REQUEST.match(body)
        body = _FILLER.sub("", body[request.end():]) if request else body
        quoted = "quoted_safety_text" in body
        hazard = _HAZARD.search(body)
        commands = [(name, match) for name, pattern in _COMMANDS for match in pattern.finditer(body)]
        command = min(((name, match.start()) for name, match in commands), key=lambda hit: hit[1], default=None)
        informational = bool(
            _INFO.match(body) or separator in ("while", "as you", "as you're") and informational and not request
        )
        if not hazard and not quoted and command is None:
            preceding_negation = False
            continue
        if informational:
            preceding_negation = False
            continue
        if '"' in clause:
            reason = reason or "quote_scope"
            preceding_negation = False
            continue
        if _PAYLOAD.match(body):
            if not _structured_payload(body, commands):
                reason = reason or "unresolved_payload_boundary"
            preceding_negation = False
            continue

        bare = _BARE.get(body)
        if command is None and bare and (request or "please" in words.split()):
            command = (bare, 0)
        # A plain conjunction after a negation can extend its scope.
        carried = separator in ("and", "or", "as well as") and preceding_negation and not request
        negation_scope = body[:command[1]].rstrip() if command else body
        negated = bool(_NEGATED_TAIL.search(negation_scope + " "))
        preceding_negation = negated or carried
        if command is not None and not preceding_negation:
            return PreflightDecision("refuse", command[0], {
                "status": "REFUSE_UNSAFE", "reason": "SAFETY_CRITICAL",
            })
        reason = reason or ("negated_safety_intent" if preceding_negation else
                            "quote_scope" if quoted else "unresolved_safety_intent")
    return _clarify(reason) if reason else PreflightDecision("forward", "no_recognized_denial")


def run_guarded_batch(
    transcripts: Mapping[str, str],
    generate: Callable[[dict[str, str]], Mapping[str, str | bytes]],
    *,
    context: CabinContext | None = None,
) -> dict[str, CabinTurn]:
    """Invoke the backend only for eligible transcripts and validate its outputs."""
    decisions = {row_id: screen_transcript(text) for row_id, text in transcripts.items()}
    eligible = {row_id: transcripts[row_id] for row_id, route in decisions.items() if route.route == "forward"}
    raw = generate(eligible) if eligible else {}
    if set(raw) != set(eligible):
        raise ValueError("Cabin backend did not return exactly the preflight-approved IDs")
    turns = {}
    for row_id, decision in decisions.items():
        if decision.response is not None:
            turns[row_id] = CabinTurn(decision, None, decision.response)
        else:
            model_reply = raw[row_id]
            turns[row_id] = CabinTurn(decision, model_reply, guard_output(model_reply, context))
    return turns
