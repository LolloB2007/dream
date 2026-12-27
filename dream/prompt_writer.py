"""Prompt writer — turns a plain-language description into an image prompt.

The old dream-tui produced seven short tag lists, banned text in images and
warned at 75 tokens. This model wants the opposite, so the system prompts here
ask for the opposite: one flowing English description, concrete, up to about
150 words, with any lettering in quotation marks exactly as it should appear.
The writer follows the user's request and adds no people or objects they did
not ask for.

It talks to the local LLM through :class:`dream.omlx.OmlxClient` (the oMLX
chat endpoint). A job that already carries a finished prompt skips this
entirely; when Hermes calls Dream it sends a finished prompt.
"""

from __future__ import annotations

import re

from dream import content_rule
from dream.omlx import OmlxClient, OmlxError

# Room for the model's thinking and its answer.
MAX_TOKENS = 4096

# The default system prompts. Both can be overridden in config.toml
# ([prompt_writer] write_system_prompt / edit_system_prompt).
DEFAULT_WRITE_SYSTEM = (
    "You write prompts for a text-to-image model. Turn the user's "
    "plain-language description into ONE flowing English description of the "
    "image — concrete and specific, up to about {max_words} words. Follow exactly what "
    "they asked for; do not add people, objects or details they did not "
    "mention. Keep the user's own words for what is in the picture, and do "
    "not replace them with vaguer or softer ones. This model can render lettering: if the user wants text inside "
    "the image, put it in quotation marks exactly as it should appear. Reply "
    "with only the prompt — no title, no explanation, no lists, no quotes "
    "around the whole thing."
)

DEFAULT_EDIT_SYSTEM = (
    "You edit an existing text-to-image prompt. You are given the current "
    "prompt and an instruction. Produce a new prompt that applies the "
    "instruction while keeping everything else the same — ONE flowing English "
    "description, concrete, up to about {max_words} words. Lettering stays in "
    "quotation marks exactly as it should appear. Do not add people or objects "
    "the user did not ask for. Keep the user's own words for what is in the "
    "picture, and do not replace them with vaguer or softer ones. Reply with "
    "only the new prompt."
)


# Refusal openers: matched at the START of the reply only, never as a
# substring anywhere (issue #1 item 5). Kept small and anchored so a normal
# prompt that happens to contain "can't" mid-text is not rejected; a prompt
# beginning with a quote character (lettering) matches none of them.
_REFUSAL_OPENERS = (
    "i can't",
    "i cannot",
    "i'm sorry",
    "sorry",
    "unfortunately",
    "as an ai",
    "i am unable",
    "i'm unable",
    "i'm not able to",
    "i won't",
)


# Text in double quotation marks, straight or typographic. Single quotes are
# left out: they cannot be told apart from apostrophes.
_QUOTED = re.compile(r'"([^"\n]+)"|\u201c([^\u201d\n]+)\u201d|\u00ab([^\u00bb\n]+)\u00bb')


def quoted_texts(text: str) -> list[str]:
    """The texts a user put in double quotation marks, in order."""
    found = ("".join(groups).strip() for groups in _QUOTED.findall(text))
    return [t for t in dict.fromkeys(found) if t]


class PromptWriter:
    """Writes and edits image prompts via the local LLM."""

    def __init__(self, omlx: OmlxClient, settings):
        self.omlx = omlx
        self.settings = settings

    def write(self, description: str) -> str:
        """Write an image prompt from a plain-language description."""
        if not description or not description.strip():
            raise ValueError("cannot write a prompt from an empty description")
        pw = self.settings.prompt_writer
        system = pw.write_system_prompt or DEFAULT_WRITE_SYSTEM.format(max_words=pw.max_words)
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": description},
        ]
        return self._chat_keeping(messages, pw.temperature, quoted_texts(description))

    def edit(self, base_prompt: str, instruction: str) -> str:
        """Edit an existing prompt given an instruction (the "Change" feature).

        Experimental: nobody has verified that reusing the seed keeps the
        picture similar with this model.
        """
        if not base_prompt or not base_prompt.strip():
            raise ValueError("cannot edit an empty prompt")
        if not instruction or not instruction.strip():
            raise ValueError("cannot edit without an instruction")
        pw = self.settings.prompt_writer
        system = pw.edit_system_prompt or DEFAULT_EDIT_SYSTEM.format(max_words=pw.max_words)
        user = f"Current prompt:\n{base_prompt}\n\nInstruction: {instruction}"
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        # Only new lettering must appear: in 'change "OPEN" to "CLOSED"' the
        # first text is in the old prompt and is meant to go.
        required = [t for t in quoted_texts(instruction) if t not in base_prompt]
        return self._chat_keeping(messages, pw.temperature, required)

    @property
    def model(self) -> str:
        """The model that writes prompts: the separate one, or the chat model."""
        return self.settings.prompt_model or self.settings.omlx_model

    def judge(self, text: str) -> bool:
        """Ask the model about the content rule. True when the text is allowed.

        Raises :class:`~dream.content_rule.ContentUnchecked` when there is no
        clear answer.
        """
        messages = [
            {"role": "system", "content": content_rule.JUDGE_SYSTEM},
            {"role": "user", "content": f"The request:\n<<<\n{text}\n>>>"},
        ]
        try:
            reply = self.omlx.chat(
                messages,
                model=self.model,
                temperature=0.0,
                max_tokens=MAX_TOKENS,
                timeout=self.settings.prompt_writer.timeout_seconds,
            )
        except OmlxError as exc:
            raise content_rule.ContentUnchecked(str(exc)) from exc
        return content_rule.read_judgement(reply)

    def _chat_keeping(self, messages: list[dict], temperature: float, required: list[str]) -> str:
        """Chat, and check that every required text is in the answer unchanged."""
        text = self._chat(messages, temperature)
        missing = [t for t in required if t not in text]
        if not missing:
            return text
        listed = ", ".join(f'"{t}"' for t in missing)
        retry = messages + [
            {"role": "assistant", "content": text},
            {"role": "user", "content": (
                f"This lettering is missing or changed: {listed}. Write the whole "
                "prompt again with it in quotation marks, exactly as given."
            )},
        ]
        text = self._chat(retry, temperature)
        if any(t not in text for t in required):
            raise ValueError("the model did not keep the text in quotation marks")
        return text

    def _chat(self, messages: list[dict], temperature: float) -> str:
        try:
            reply = self.omlx.chat(
                messages,
                model=self.model,
                temperature=temperature,
                max_tokens=MAX_TOKENS,
                timeout=self.settings.prompt_writer.timeout_seconds,
            )
        except OmlxError as exc:
            raise OmlxError(f"prompt writing failed: {exc}") from exc
        text = reply.strip()
        if not text:
            # Issue #1 item 5: an empty reply must fail the job, not produce an
            # image from an empty prompt.
            raise ValueError("the model returned an empty reply")
        # Normalize curly apostrophes (models often emit U+2019) and lowercase
        # so the refusal check matches both forms (issue #1 item 5).
        normalized = text.replace("\u2019", "'").lower()
        if normalized.startswith(_REFUSAL_OPENERS):
            raise ValueError("the model declined to write a prompt")
        return text
