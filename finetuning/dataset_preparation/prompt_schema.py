"""Shared prompt construction and parsing rules for AIonopedia fine-tuning."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


pattern_solute = re.compile(r"solute\s+(\S+)")
pattern_cation = re.compile(r"cation\s+(\S+)")
pattern_anion = re.compile(r"anion\s+(\S+)")
pattern_solvent = re.compile(r"solvent\s+(\S+)")
pattern_temp = re.compile(r"temperature\s+([\d.]+)K")


class PromptType(str, Enum):
    """The four prompt layouts used by AIonopedia."""

    SOLUTE_SOLVENT = "solute-solvent"
    SOLUTE_IL = "solute-il"
    IL_TEMPERATURE = "il-temperature"
    IL = "il"


@dataclass(frozen=True)
class ParsedPrompt:
    """Structured fields recovered from one validated prompt."""

    prompt_type: PromptType
    solute: str | None = None
    temperature: str | None = None
    cation: str | None = None
    anion: str | None = None
    solvent: str | None = None

    def group_components(self, group_by: str) -> tuple[str, ...]:
        """Return the leakage-control group for a split mode."""
        if group_by == "cation":
            if self.cation is not None:
                return ("cation", self.cation)
            if self.solvent is not None:
                return ("solvent", self.solvent)

        if group_by == "cation-anion":
            if self.cation is not None and self.anion is not None:
                return ("cation-anion", self.cation, self.anion)
            if self.solute is not None and self.solvent is not None:
                return ("solute-solvent", self.solute, self.solvent)

        if group_by == "ternary":
            if (
                self.prompt_type is PromptType.SOLUTE_IL
                and self.solute is not None
                and self.cation is not None
                and self.anion is not None
            ):
                return ("solute-cation-anion", self.solute, self.cation, self.anion)
            raise ValueError(
                "ternary grouping is only valid for solute-temperature-cation-anion prompts"
            )

        raise ValueError(f"Unsupported group mode for this prompt: {group_by}")


def parse_prompt(prompt: str) -> ParsedPrompt:
    """Parse one prompt using the same component patterns as pretraining."""
    solute_match = pattern_solute.search(prompt)
    cation_match = pattern_cation.search(prompt)
    anion_match = pattern_anion.search(prompt)
    solvent_match = pattern_solvent.search(prompt)
    temp_match = pattern_temp.search(prompt)

    solute = solute_match.group(1).strip() if solute_match else None
    cation = cation_match.group(1).strip() if cation_match else None
    anion = anion_match.group(1).strip() if anion_match else None
    solvent = solvent_match.group(1).strip() if solvent_match else None
    temperature = temp_match.group(1).strip() if temp_match else None

    if solvent and solute and temperature and not cation and not anion:
        prompt_type = PromptType.SOLUTE_SOLVENT
    elif cation and anion and solute and temperature and not solvent:
        prompt_type = PromptType.SOLUTE_IL
    elif cation and anion and temperature and not solute and not solvent:
        prompt_type = PromptType.IL_TEMPERATURE
    elif cation and anion and not solute and not temperature and not solvent:
        prompt_type = PromptType.IL
    else:
        raise ValueError("Prompt does not match any supported AIonopedia layout")

    return ParsedPrompt(
        prompt_type=prompt_type,
        solute=solute,
        temperature=temperature,
        cation=cation,
        anion=anion,
        solvent=solvent,
    )


def build_prompt(
    prompt_type: PromptType,
    *,
    solute: str | None = None,
    temperature: str | None = None,
    cation: str | None = None,
    anion: str | None = None,
    solvent: str | None = None,
) -> str:
    """Construct one prompt in the exact format consumed by fine-tuning."""
    if prompt_type is PromptType.SOLUTE_SOLVENT:
        prompt = f"solute {solute} temperature {temperature}K solvent {solvent}"
    elif prompt_type is PromptType.SOLUTE_IL:
        prompt = (
            f"solute {solute} temperature {temperature}K "
            f"cation {cation} anion {anion}"
        )
    elif prompt_type is PromptType.IL_TEMPERATURE:
        prompt = f"temperature {temperature}K cation {cation} anion {anion}"
    elif prompt_type is PromptType.IL:
        prompt = f"cation {cation} anion {anion}"
    else:
        raise ValueError(f"Unsupported prompt type: {prompt_type}")

    parse_prompt(prompt)
    return prompt
