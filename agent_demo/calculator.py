"""Property inference using user-trained, property-specific checkpoints.

No fine-tuned property models are distributed with this repository. To use the
full calculator, users must fine-tune and retain seven checkpoints: solvation,
transfer, density, surface tension, viscosity, melting point, and organic-
solvent transfer. Hydration is derived from the solvation and transfer models.
"""

from __future__ import annotations

import gc
import json
import math
import re
from contextlib import nullcontext
from pathlib import Path

import torch
from torch_geometric.data import Batch

from model import NORMALIZATION_FILE, init_model
from utils import empty_graph, find_equivalent_smiles, smiles_to_graph
from decimal import Decimal, InvalidOperation

MODEL_PROPERTIES = frozenset(
    {
        "solvation",
        "transfer",
        "density",
        "tension",
        "viscosity",
        "melt",
        "transfer_organic",
    }
)
SUPPORTED_PROPERTIES = MODEL_PROPERTIES | {"hydration"}
PROPERTY_UNITS = {
    "solvation": "kcal/mol",
    "transfer": "kcal/mol",
    "density": "g/cm^3",
    "tension": "mN/m",
    "viscosity": "mPa*s",
    "melt": "K",
    "hydration": "kcal/mol",
    "transfer_organic": "kcal/mol",
}


class PropertyCalculator:
    """Run scalar property inference with checkpoints trained by the user."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.pattern_solute = re.compile(r"solute\s+(\S+)")
        self.pattern_cation = re.compile(r"cation\s+(\S+)")
        self.pattern_anion = re.compile(r"anion\s+(\S+)")
        self.pattern_solvent = re.compile(r"solvent\s+(\S+)")
        self.pattern_temp = re.compile(r"temperature\s+([\d.]+)K")
        self.lora_model = None
        self._loaded_property = None
        self._normalization_cache: dict[str, tuple[float, float]] = {}

    def _release_loaded_model(self) -> None:
        self.lora_model = None
        self._loaded_property = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _get_model(self, property_name: str):
        if self.lora_model is None or self._loaded_property != property_name:
            self._release_loaded_model()
            self.lora_model = init_model(self.tokenizer, property_name)
            # The historical scalar-property path used full-model BF16 on CUDA;
            # MoleculeSearcher intentionally keeps the mixed-dtype model returned
            # by init_model for checkpoint-compatible candidate ranking.
            if self.lora_model.device.type == "cuda":
                self.lora_model.to(dtype=torch.bfloat16)
            self._loaded_property = property_name
        return self.lora_model

    def _normalization_for(self, property_name: str, model) -> tuple[float, float]:
        if property_name in self._normalization_cache:
            return self._normalization_cache[property_name]

        path = Path(model.checkpoint_dir) / NORMALIZATION_FILE
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        try:
            mean = float(payload["mean"])
            std = float(payload["std"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"{path} must contain numeric 'mean' and 'std' values."
            ) from error
        if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
            raise ValueError(
                f"{path} contains invalid normalization statistics: "
                f"mean={mean}, std={std}."
            )
        self._normalization_cache[property_name] = (mean, std)
        return mean, std

    @staticmethod
    def _model_dtype(model) -> torch.dtype:
        for parameter in model.parameters():
            if parameter.is_floating_point():
                return parameter.dtype
        return torch.float32

    def prepare_single_example(self, prompt: str, model=None) -> dict[str, object]:
        """Convert one supported prompt into a checkpoint-compatible batch."""
        if model is None:
            model = self.lora_model
        if model is None:
            raise RuntimeError("No property model has been loaded.")

        cation_match = self.pattern_cation.search(prompt)
        anion_match = self.pattern_anion.search(prompt)
        solvent_match = self.pattern_solvent.search(prompt)
        solute_match = self.pattern_solute.search(prompt)
        temp_match = self.pattern_temp.search(prompt)

        cation_smiles = (
            cation_match.group(1).strip()
            if cation_match
            else solvent_match.group(1).strip()
            if solvent_match
            else ""
        )
        anion_smiles = anion_match.group(1).strip() if anion_match else ""
        solute_smiles = solute_match.group(1).strip() if solute_match else ""
        temperature = (
            float(temp_match.group(1).strip()) / 1000.0
            if temp_match
            else 0.0
        )

        if solvent_match and not cation_match and not anion_match and solute_match and temp_match:
            prompt_type = 0
        elif not solvent_match and cation_match and anion_match and solute_match and temp_match:
            prompt_type = 1
        elif not solvent_match and cation_match and anion_match and not solute_match and temp_match:
            prompt_type = 2
        elif not solvent_match and cation_match and anion_match and not solute_match and not temp_match:
            prompt_type = 3
        else:
            raise ValueError(f"Unsupported property prompt format: {prompt!r}")

        tokenized = self.tokenizer(
            prompt,
            padding=False,
            truncation=False,
            return_tensors=None,
        )
        dtype = self._model_dtype(model)

        def make_graph(smiles: str):
            graph = smiles_to_graph(smiles) if smiles else empty_graph()
            graph.x = graph.x.to(dtype=dtype)
            graph.edge_attr = graph.edge_attr.to(dtype=dtype)
            return graph

        batched = {
            "input_ids": torch.tensor(
                [tokenized["input_ids"]],
                dtype=torch.long,
            ),
            "attention_mask": torch.tensor(
                [tokenized["attention_mask"]],
                dtype=torch.long,
            ),
            "cation_graph": Batch.from_data_list([make_graph(cation_smiles)]),
            "anion_graph": Batch.from_data_list([make_graph(anion_smiles)]),
            "solute_graph": Batch.from_data_list([make_graph(solute_smiles)]),
            "temp": torch.tensor([[temperature]], dtype=dtype),
            "property": torch.tensor([prompt_type], dtype=torch.long),
        }
        for name, value in batched.items():
            if hasattr(value, "to"):
                batched[name] = value.to(model.device)
        return batched

    def predict(self, prompt: str, property_name: str) -> float:
        """Predict one value and restore the checkpoint's physical scale."""
        if property_name not in MODEL_PROPERTIES:
            raise ValueError(
                f"No direct checkpoint exists for {property_name!r}; expected one "
                f"of {sorted(MODEL_PROPERTIES)}."
            )
        model = self._get_model(property_name)
        autocast = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if model.device.type == "cuda"
            else nullcontext()
        )
        with torch.no_grad(), autocast:
            outputs = model(**self.prepare_single_example(prompt, model))
            normalized_prediction = float(outputs["logits"].item())
        mean, std = self._normalization_for(property_name, model)
        return normalized_prediction * std + mean

    def compute_property_average(self, prompt: str, property_name: str) -> float:
        """Compatibility wrapper retained for MoleculeSearcher."""
        return self.predict(prompt, property_name)

    @staticmethod
    def _canonicalize_optional(smiles: str, field_name: str) -> str:
        value = str(smiles or "").strip()
        if not value:
            return ""
        canonical = find_equivalent_smiles(value)
        if canonical is None:
            raise ValueError(f"Invalid {field_name} SMILES: {value!r}")
        return canonical

    @staticmethod
    def _require_fields(**values: str) -> None:
        missing = [name for name, value in values.items() if not value]
        if missing:
            raise ValueError(
                "Missing required molecular inputs: " + ", ".join(missing)
            )

    def calculator(
        self,
        property_string="",
        cation_SMILES="",
        anion_SMILES="",
        solute_SMILES="",
        solvent_SMILES="",
        Temp="",
    ) -> str:
        """Calculate one supported property from user-supplied molecular inputs."""
        property_name = str(
            property_string or ""
        ).strip().lower()

        if property_name not in SUPPORTED_PROPERTIES:
            raise ValueError(
                f"Unsupported property {property_name!r}; expected one of "
                f"{sorted(SUPPORTED_PROPERTIES)}."
            )

        # Keep the original decimal meaning of the user's input.
        raw_temperature_text = str(
            Temp if Temp not in ("", None) else "298"
        ).strip()

        try:
            temperature_decimal = Decimal(raw_temperature_text)
        except InvalidOperation as error:
            raise ValueError(
                f"Temperature must be numeric; got "
                f"{raw_temperature_text!r}."
            ) from error

        if (
            not temperature_decimal.is_finite()
            or temperature_decimal <= 0
        ):
            raise ValueError(
                "Temperature must be a positive finite value; "
                f"got {raw_temperature_text!r}."
            )

        # Convert scientific notation to ordinary decimal notation.
        #
        # Examples:
        #   "2.98e2"  -> "298"
        #   "3e2"     -> "300"
        #   "298.15"  -> "298.15"
        #   "273.150" -> "273.15"
        temperature_text = format(
            temperature_decimal,
            "f",
        )

        if "." in temperature_text:
            temperature_text = (
                temperature_text
                .rstrip("0")
                .rstrip(".")
            )

        # Used later for the recommended-temperature warning.
        temperature = float(temperature_decimal)

        cation = self._canonicalize_optional(
            cation_SMILES,
            "cation",
        )
        anion = self._canonicalize_optional(
            anion_SMILES,
            "anion",
        )
        solute = self._canonicalize_optional(
            solute_SMILES,
            "solute",
        )
        solvent = self._canonicalize_optional(
            solvent_SMILES,
            "solvent",
        )

        if property_name in {
            "solvation",
            "transfer",
            "hydration",
        }:
            self._require_fields(
                cation=cation,
                anion=anion,
                solute=solute,
            )

        elif property_name in {
            "density",
            "melt",
            "tension",
            "viscosity",
        }:
            self._require_fields(
                cation=cation,
                anion=anion,
            )

        else:
            self._require_fields(
                solvent=solvent,
                solute=solute,
            )

        property_prompts = {
            "solvation": (
                f"solute {solute} "
                f"temperature {temperature_text}K "
                f"cation {cation} anion {anion}"
            ),
            "transfer": (
                f"solute {solute} "
                f"temperature {temperature_text}K "
                f"cation {cation} anion {anion}"
            ),
            "density": (
                f"temperature {temperature_text}K "
                f"cation {cation} anion {anion}"
            ),
            "tension": (
                f"temperature {temperature_text}K "
                f"cation {cation} anion {anion}"
            ),
            "viscosity": (
                f"temperature {temperature_text}K "
                f"cation {cation} anion {anion}"
            ),
            "melt": (
                f"cation {cation} anion {anion}"
            ),
            "hydration": [
                (
                    f"solute {solute} "
                    f"temperature {temperature_text}K "
                    f"cation {cation} anion {anion}"
                ),
                (
                    f"solute {solute} "
                    f"temperature {temperature_text}K "
                    f"cation {cation} anion {anion}"
                ),
            ],
            "transfer_organic": (
                f"solute {solute} "
                f"temperature {temperature_text}K "
                f"solvent {solvent}"
            ),
        }

        if property_name == "hydration":
            result = self.predict(
                property_prompts["hydration"][0],
                "solvation",
            )
            result += self.predict(
                property_prompts["hydration"][1],
                "transfer",
            )

        elif property_name == "viscosity":
            result = 10 ** self.predict(
                property_prompts[property_name],
                property_name,
            )

        else:
            result = self.predict(
                property_prompts[property_name],
                property_name,
            )

        warning = ""

        if (
            property_name != "melt"
            and not 273 <= temperature <= 373
        ):
            warning = (
                " (The temperature exceeds the normal range "
                "of the system. Please use the data at your "
                "own risk.)"
            )

        return (
            f"{result:.4f} "
            f"{PROPERTY_UNITS[property_name]}"
            f"{warning}"
        )
