import base64
import os
import sys
from pathlib import Path
from rdkit import Chem
import torch
from torch_geometric.data import Data
from rdkit.Chem import rdMolDescriptors, Descriptors
import numpy as np
from dataclasses import dataclass
from typing import Any, Callable, Dict

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from data_processing.smiles_to_graph_generate import (  # noqa: E402
    smiles_to_graph as _build_checkpoint_graph,
)

_OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
_OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
_EXPLICIT_BASE_URL = os.getenv("OPENAI_BASE_URL")
_EXPLICIT_MODEL = os.getenv("AIONOPEDIA_AGENT_MODEL")


if _OPENROUTER_API_KEY:
    # OpenRouter credentials use the OpenRouter endpoint by default.
    API_KEY = _OPENROUTER_API_KEY
    BASE_URL = (
        _EXPLICIT_BASE_URL
        or "https://openrouter.ai/api/v1"
    )
    MODEL = _EXPLICIT_MODEL or "openai/gpt-5"

    # This request field is OpenRouter-specific.
    DEFAULT_PROVIDER_CONFIG = {
        "only": ["openai"],
        "allow_fallbacks": False,
    }

elif _OPENAI_API_KEY:
    # OPENAI_API_KEY without an explicit override is routed to OpenAI,
    # not to OpenRouter.
    API_KEY = _OPENAI_API_KEY
    BASE_URL = (
        _EXPLICIT_BASE_URL
        or "https://api.openai.com/v1"
    )
    MODEL = _EXPLICIT_MODEL or "gpt-5"

    # Do not send OpenRouter provider routing fields to OpenAI or to a
    # generic OpenAI-compatible endpoint.
    DEFAULT_PROVIDER_CONFIG = None

else:
    raise RuntimeError(
        "No agent API credential was found. Set either "
        "OPENROUTER_API_KEY or OPENAI_API_KEY."
    )

def image_to_data_url(path, mime="image/jpeg"):
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime};base64,{b64}"

_DECIMER_PREDICT_SMILES = None
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

def _get_decimer_predictor():
    global _DECIMER_PREDICT_SMILES
    if _DECIMER_PREDICT_SMILES is None:
        from DECIMER import predict_SMILES
        _DECIMER_PREDICT_SMILES = predict_SMILES
    return _DECIMER_PREDICT_SMILES

def _looks_like_image_path(value):
    suffix = Path(str(value).strip().strip('"')).suffix.lower()
    return suffix in _IMAGE_SUFFIXES

def molecule_processor(molecule_input="", input_type="auto"):
    """Return a canonical SMILES from either a SMILES string or a molecule image path."""
    raw = str(molecule_input or "").strip().strip('"')
    if not raw:
        return "[TOOL ERROR] No molecule input provided."

    mode = str(input_type or "auto").strip().lower()
    if mode == "auto":
        mode = "image" if _looks_like_image_path(raw) else "smiles"

    if mode == "image":
        image_path = Path(raw)
        if not image_path.exists():
            return f"[TOOL ERROR] Image file not found: {raw}"
        predictor = _get_decimer_predictor()
        predicted_smiles = predictor(str(image_path))
        canonical = find_equivalent_smiles(predicted_smiles)
        if canonical:
            return canonical
        return f"[TOOL ERROR] DECIMER predicted invalid SMILES: {predicted_smiles}"

    if mode == "smiles":
        canonical = find_equivalent_smiles(raw)
        if canonical:
            return canonical
        return f"[TOOL ERROR] Invalid SMILES: {raw}"

    return f"[TOOL ERROR] Unsupported input_type: {input_type}. Use 'auto', 'smiles', or 'image'."

class StepTracer:
    def __init__(self, enable_print: bool = True):
        self.enable_print = enable_print
        self.steps = []

    def log_rationale(self, step: int, rationale: str):
        msg = f"[Step {step}] {rationale.strip()}"
        self.steps.append(msg)
        if self.enable_print:
            print(msg)

    def log_tool_call(self, step: int, name: str, args: dict):
        if name == "code_interpreter" and isinstance(args, dict) and "code" in args:
            msg = f"[Step {step}] ToolCall: {name}\n```python\n{args.get('code', '').strip()}\n```"
        else:
            msg = f"[Step {step}] ToolCall: {name}({args})"
        self.steps.append(msg)
        if self.enable_print:
            print(msg)

    def log_observation(self, step: int, name: str, observation: str):
        msg = f"[Step {step}] Observation[{name}]: {observation.strip()}"
        self.steps.append(msg)
        if self.enable_print:
            print(msg)

    def log_final(self, text: str):
        msg = f"[Final Answer] {text.strip()}"
        self.steps.append(msg)
        if self.enable_print:
            print(msg)

def empty_graph():
    return Data(
        x=torch.empty(0, 35),
        edge_index=torch.empty(2, 0, dtype=torch.long),
        edge_attr=torch.empty(0, 11),
    )

def smiles_to_graph(smiles: str) -> Data:
    """Build checkpoint-compatible graph features for agent inference."""
    graph = _build_checkpoint_graph(smiles)
    graph.x = graph.x.to(torch.bfloat16)
    if graph.edge_attr.numel():
        graph.edge_attr = graph.edge_attr.to(torch.bfloat16)
    return graph

def find_equivalent_smiles(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        return Chem.MolToSmiles(mol, canonical=True)
    return None

def smiles_to_tensor(smiles):
    mol = Chem.MolFromSmiles(smiles)
    
    hba = rdMolDescriptors.CalcNumHBA(mol)
    hbd = rdMolDescriptors.CalcNumHBD(mol)
    
    rtb = rdMolDescriptors.CalcNumRotatableBonds(mol)
    psa = rdMolDescriptors.CalcTPSA(mol)
    stereo = rdMolDescriptors.CalcNumAtomStereoCenters(mol)
    
    logp, mr = rdMolDescriptors.CalcCrippenDescriptors(mol)
    csp3 = rdMolDescriptors.CalcFractionCSP3(mol)
    
    nrings = rdMolDescriptors.CalcNumRings(mol)
    nrings_h = rdMolDescriptors.CalcNumHeterocycles(mol)
    nrings_ar = rdMolDescriptors.CalcNumAromaticRings(mol)
    nrings_ar_h = rdMolDescriptors.CalcNumAromaticHeterocycles(mol)
    
    spiro = rdMolDescriptors.CalcNumSpiroAtoms(mol)
    
    mw = rdMolDescriptors._CalcMolWt(mol)
    
    atm_hetero = rdMolDescriptors.CalcNumHeteroatoms(mol)
    atm_heavy = mol.GetNumHeavyAtoms()
    kappa1 = Descriptors.Kappa1(mol)
    kappa2 = Descriptors.Kappa2(mol)
    kappa3 = Descriptors.Kappa3(mol)
    
    # Balaban J index.
    balaban_j = Descriptors.BalabanJ(mol)
    # Bertz complexity.
    bertz_ct = Descriptors.BertzCT(mol)
    

    
    # Combine the molecular descriptors into one feature array.
    fps = np.array([
        hba, hbd, rtb, psa/10, stereo, logp, mr/10, csp3, 
        nrings, nrings_h, nrings_ar, nrings_ar_h, 
        spiro*1000, mw/100, atm_hetero, atm_heavy/10,
        kappa1, kappa2, kappa3/1000,
        balaban_j,
        bertz_ct/100,
    ])
    fps_features = torch.tensor(fps, dtype=torch.float16)
    return fps_features


# Shared tool abstraction.
@dataclass
class Tool:
    name: str
    description: str
    func: Callable[..., Any]
    # JSON Schema used for function calling; keep it aligned with func.
    parameters: Dict[str, Any]

    def to_openai_tool(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }
