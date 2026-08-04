from contextlib import nullcontext
import json
import math
import os
import re
from rdkit import Chem, DataStructs
import torch
import pandas as pd
from rdkit.Chem import rdMolDescriptors
from itertools import product
from torch_geometric.data import Batch
from typing import List
from pathlib import Path
from utils import find_equivalent_smiles, smiles_to_graph, empty_graph
from pubchem_search import query_pubchem_for_similar_compounds, check_and_download, smiles_from_pubchem_cids
from model import NORMALIZATION_FILE, init_model
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
try:
    import chemfp
except ImportError:
    chemfp = None
from rdkit.Chem.MACCSkeys import GenMACCSKeys

if chemfp is not None:
    family = chemfp.get_fingerprint_family("ChemFP-Substruct-RDKit")
    fptype = family()
    fptype.get_type()
else:
    fptype = None

AGENT_DEMO_DIR = Path(__file__).resolve().parent
DEFAULT_CANDIDATE_DATA_ROOT = AGENT_DEMO_DIR / "candidate_pool_examples"
DEFAULT_DATASET_PROFILE = "primary"
SECONDARY_DATASET_PROFILE = "secondary"
SWITCH_TO_NEW_DATASET_THRESHOLD = 0.5
SWITCH_TO_NEW_DATASET_SMILES = {
    "FC(F)(F)C(F)(F)[P-](F)(F)(F)(C(F)(F)C(F)(F)F)C(F)(F)C(F)(F)F",
    "FC(F)(F)C(F)(F)C(F)(F)[P-](F)(F)(F)(C(F)(F)C(F)(F)C(F)(F)F)C(F)(F)C(F)(F)C(F)(F)F",
}

PUBCHEM_FP_CACHE_FILES = []
_PUBCHEM_FP_BITS_CACHE = None
_PUBCHEM_FP_BV_CACHE = {}


def default_candidate_configuration(candidate_data_root=None):
    """Return the documented two-profile candidate-pool layout.

    The repository ships only tiny schema examples. For real searches, point
    AIONOPEDIA_CANDIDATE_DATA_DIR (or candidate_data_root) to private/user-built
    files with the same layout.
    """
    configured_root = candidate_data_root or os.getenv("AIONOPEDIA_CANDIDATE_DATA_DIR")
    root = Path(configured_root).expanduser() if configured_root else DEFAULT_CANDIDATE_DATA_ROOT
    root = root.resolve()
    profiles = {
        "primary": {
            "local_expansion_csv": root / "primary" / "deduplicated_il_candidates.csv",
            "initial_solvation_csv": root / "primary" / "initial_solvation_candidates.csv",
        },
        "secondary": {
            "local_expansion_csv": root / "secondary" / "deduplicated_il_candidates.csv",
            "initial_solvation_csv": root / "secondary" / "initial_solvation_candidates.csv",
        },
    }
    return profiles, root / "solute_candidates.csv"


def configure_pubchem_fp_cache_files(paths):
    """Set optional fingerprint-cache files for the current search process."""
    global PUBCHEM_FP_CACHE_FILES, _PUBCHEM_FP_BITS_CACHE, _PUBCHEM_FP_BV_CACHE
    PUBCHEM_FP_CACHE_FILES = [Path(path).expanduser().resolve() for path in paths]
    _PUBCHEM_FP_BITS_CACHE = None
    _PUBCHEM_FP_BV_CACHE = {}


def build_all_combinations(cation_list, anion_list):
    # This builds len(cations) * len(anions) combinations.
    return [find_equivalent_smiles(f"{c}.{a}") for c, a in product(cation_list, anion_list)]

def split_ionic_smiles(smiles_list):
    """
    Input: a list of SMILES strings, including complete ionic liquids.
    Output: cation_list and anion_list, two lists of equal length.
    """
    cation_list = []
    anion_list = []

    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            print(f"Invalid SMILES: {smi}")
            continue

        # Get molecular fragments.
        frags = Chem.GetMolFrags(mol, asMols=True)

        cat = None
        an = None

        for frag in frags:
            charge = Chem.GetFormalCharge(frag)
            frag_smi = Chem.MolToSmiles(frag, canonical=True)

            if charge > 0:
                cat = frag_smi
            elif charge < 0:
                an = frag_smi

        if cat and an:
            cation_list.append(cat)
            anion_list.append(an)
        else:
            print(f"Warning: Could not split charges correctly for {smi}")

    return cation_list, anion_list

def bitstr_to_explicit_bitvect(bit_str):
    bv = DataStructs.ExplicitBitVect(len(bit_str))
    for i, c in enumerate(bit_str):
        if c == '1':
            bv.SetBit(i)
    return bv

def canonicalize_smiles_for_fp_cache(smiles):
    if smiles is None:
        return ""
    smiles = str(smiles).strip()
    if not smiles:
        return ""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    return Chem.MolToSmiles(mol, canonical=True)

def _add_fp_mapping(cache, smiles, bits):
    if pd.isna(smiles) or pd.isna(bits):
        return
    smiles = str(smiles).strip()
    bits = str(bits).strip()
    if not smiles or not bits:
        return
    cache[smiles] = bits
    canonical = canonicalize_smiles_for_fp_cache(smiles)
    if canonical:
        cache[canonical] = bits

def load_pubchem_fp_bits_cache():
    global _PUBCHEM_FP_BITS_CACHE
    if _PUBCHEM_FP_BITS_CACHE is not None:
        return _PUBCHEM_FP_BITS_CACHE

    cache = {}
    for file_name in PUBCHEM_FP_CACHE_FILES:
        path = Path(file_name)
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if {"canonical_smiles", "pubchem_fp_bits"}.issubset(df.columns):
            for smiles, bits in zip(df["canonical_smiles"], df["pubchem_fp_bits"]):
                _add_fp_mapping(cache, smiles, bits)
        if {"cation_canonical_smiles", "cation_pubchem_fp_bits"}.issubset(df.columns):
            for smiles, bits in zip(df["cation_canonical_smiles"], df["cation_pubchem_fp_bits"]):
                _add_fp_mapping(cache, smiles, bits)
        if {"anion_canonical_smiles", "anion_pubchem_fp_bits"}.issubset(df.columns):
            for smiles, bits in zip(df["anion_canonical_smiles"], df["anion_pubchem_fp_bits"]):
                _add_fp_mapping(cache, smiles, bits)

    _PUBCHEM_FP_BITS_CACHE = cache
    if cache:
        print(f"Loaded cached PubChem fingerprints: {len(cache)} SMILES", flush=True)
    return _PUBCHEM_FP_BITS_CACHE

def get_cached_pubchem_fp_bits(smiles):
    cache = load_pubchem_fp_bits_cache()
    keys = [str(smiles).strip(), canonicalize_smiles_for_fp_cache(smiles)]
    for key in keys:
        if key in cache:
            return cache[key], key
    return None, None

def _progress_iter(iterable, desc):
    total = len(iterable) if hasattr(iterable, "__len__") else None
    try:
        from tqdm.auto import tqdm
        return tqdm(iterable, total=total, desc=desc)
    except Exception:
        def _fallback():
            for idx, item in enumerate(iterable, start=1):
                if total:
                    print(f"{desc}: {idx}/{total}", flush=True)
                else:
                    print(f"{desc}: {idx}", flush=True)
                yield item
        return _fallback()

def combine_fragment_fingerprints(smiles):
    fragments = [frag for frag in str(smiles).split(".") if frag]
    if len(fragments) <= 1:
        return None

    combined = None
    for frag in fragments:
        frag_fp = get_pubchem_fingerprint(frag)
        if combined is None:
            combined = DataStructs.ExplicitBitVect(frag_fp.GetNumBits())
        for bit in frag_fp.GetOnBits():
            combined.SetBit(int(bit))
    return combined

def get_concat_fingerprint(smiles):
    mol = Chem.MolFromSmiles(smiles)
    # 1) PubChem fingerprint (assuming fptype.from_smistring returns bytes/bytearray).
    pub_str = get_pubchem_fingerprint(smiles).ToBitString()

    # 2) Morgan fingerprint.
    morgan = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol,
                                                            radius=2,
                                                            nBits=1024)
    morgan_str = morgan.ToBitString()

    # 3) MACCS keys (it returns 167 bits, so keep the full 167-bit string).
    maccs = GenMACCSKeys(mol)
    maccs_str = maccs.ToBitString()  # Length: 167.

    # 4) Atom-pair fingerprint.
    atompair = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(mol,nBits=1024)

    atompair_str = atompair.ToBitString()

    combined_str = pub_str + morgan_str + maccs_str + atompair_str

    # Convert to ExplicitBitVect.
    return bitstr_to_explicit_bitvect(combined_str)

def get_pubchem_fingerprint(smiles):
    bits, cache_key = get_cached_pubchem_fp_bits(smiles)
    if bits is not None:
        if cache_key not in _PUBCHEM_FP_BV_CACHE:
            _PUBCHEM_FP_BV_CACHE[cache_key] = bitstr_to_explicit_bitvect(bits)
        return _PUBCHEM_FP_BV_CACHE[cache_key]

    fragment_fp = combine_fragment_fingerprints(smiles)
    if fragment_fp is not None:
        return fragment_fp

    if fptype is None:
        raise ValueError(
            "No cached PubChem fingerprint found for "
            f"{smiles!r}, and chemfp is not available. "
            "Generate a pubchem_fingerprint_cache_881.csv file with "
            "precompute_pubchem_fingerprints.py, or install chemfp."
        )

    pub_fp = fptype.from_smistring(smiles)
    pub_str = ''.join(format(byte, '08b')[::-1] for byte in pub_fp)[:881]
    cache_key = canonicalize_smiles_for_fp_cache(smiles)
    _PUBCHEM_FP_BV_CACHE[cache_key] = bitstr_to_explicit_bitvect(pub_str)
    return _PUBCHEM_FP_BV_CACHE[cache_key]

class MoleculeSearcher:
    def __init__(
        self,
        tokenizer,
        *,
        candidate_data_root=None,
        dataset_profiles=None,
        solute_csv=None,
        fingerprint_cache_files=None,
    ):
        self.tokenizer = tokenizer
        default_profiles, default_solute_csv = default_candidate_configuration(candidate_data_root)
        profiles = dataset_profiles or default_profiles
        self.dataset_profiles = {
            profile: {key: Path(path).expanduser().resolve() for key, path in files.items()}
            for profile, files in profiles.items()
        }
        required_profiles = {DEFAULT_DATASET_PROFILE, SECONDARY_DATASET_PROFILE}
        missing_profiles = required_profiles.difference(self.dataset_profiles)
        if missing_profiles:
            raise ValueError(
                "dataset_profiles must define both 'primary' and 'secondary'; missing: "
                + ", ".join(sorted(missing_profiles))
            )
        for profile, files in self.dataset_profiles.items():
            missing_keys = {"local_expansion_csv", "initial_solvation_csv"}.difference(files)
            if missing_keys:
                raise ValueError(
                    f"Dataset profile {profile!r} is missing: "
                    + ", ".join(sorted(missing_keys))
                )

        self.solute_csv = Path(solute_csv or default_solute_csv).expanduser().resolve()
        self.dataset_profile = DEFAULT_DATASET_PROFILE
        self._dataset_df_cache = {}
        self._normalization_cache = {}
        self.pattern_solute = re.compile(r"solute\s+(\S+)")
        self.pattern_cation = re.compile(r'cation\s+(\S+)')
        self.pattern_anion = re.compile(r'anion\s+(\S+)')
        self.pattern_solvent = re.compile(r'solvent\s+(\S+)')
        self.pattern_temp = re.compile(r"temperature\s+([\d.]+)K")

        if fingerprint_cache_files is None:
            cache_dirs = {path.parent for files in self.dataset_profiles.values() for path in files.values()}
            fingerprint_cache_files = [
                directory / "pubchem_fingerprint_cache_881.csv"
                for directory in sorted(cache_dirs, key=str)
            ]
        configure_pubchem_fp_cache_files(fingerprint_cache_files)

    def set_dataset_profile(self, profile):
        if profile not in self.dataset_profiles:
            raise ValueError(f"Unknown dataset profile: {profile}")
        self.dataset_profile = profile

    def get_dataset_path(self, dataset_key):
        path = self.dataset_profiles[self.dataset_profile][dataset_key]
        if not path.exists():
            raise FileNotFoundError(
                f"Candidate-pool file not found for profile {self.dataset_profile!r}: {path}. "
                "The study candidate pools are not distributed; provide files with the "
                "documented schema or set AIONOPEDIA_CANDIDATE_DATA_DIR."
            )
        return path

    def read_dataset_csv(self, dataset_key):
        path = self.get_dataset_path(dataset_key)
        cache_key = (self.dataset_profile, dataset_key)
        if cache_key not in self._dataset_df_cache:
            frame = pd.read_csv(path)
            required_columns = {"cation_smiles", "anion_smiles"}
            missing_columns = required_columns.difference(frame.columns)
            if missing_columns:
                raise ValueError(
                    f"{path} is missing required columns: "
                    + ", ".join(sorted(missing_columns))
                )
            print(f"Using {self.dataset_profile} candidate pool: {path}", flush=True)
            self._dataset_df_cache[cache_key] = frame
        return self._dataset_df_cache[cache_key]

    def read_solute_csv(self):
        cache_key = ("shared", "solute_csv")
        if cache_key not in self._dataset_df_cache:
            if not self.solute_csv.is_file():
                raise FileNotFoundError(
                    f"Solute candidate-pool file not found: {self.solute_csv}. "
                    "The study candidate pool is not distributed; provide a CSV with a "
                    "'solute_smiles' column."
                )
            frame = pd.read_csv(self.solute_csv)
            if "solute_smiles" not in frame.columns:
                raise ValueError(f"{self.solute_csv} must contain a 'solute_smiles' column.")
            self._dataset_df_cache[cache_key] = frame
        return self._dataset_df_cache[cache_key]

    def should_switch_to_new_dataset(self, top_initial_results):
        if self.dataset_profile != DEFAULT_DATASET_PROFILE or not top_initial_results:
            return False

        target_smiles = {canonicalize_smiles_for_fp_cache(smi) for smi in SWITCH_TO_NEW_DATASET_SMILES}
        target_smiles.discard("")
        target_hits = 0
        for item in top_initial_results:
            candidate_smiles = {
                canonicalize_smiles_for_fp_cache(item.get("cation_SMILES", "")),
                canonicalize_smiles_for_fp_cache(item.get("anion_SMILES", "")),
            }
            if candidate_smiles & target_smiles:
                target_hits += 1

        frequency = target_hits / len(top_initial_results)
        print(
            f"Initial beam trigger frequency for the secondary dataset: "
            f"{target_hits}/{len(top_initial_results)} = {frequency:.3f}",
            flush=True,
        )
        return frequency > SWITCH_TO_NEW_DATASET_THRESHOLD

    def adjust_beam_width_for_initial_diversity(self, initial_candidates, beam_width, expanded_beam_width=10, min_unique_ions=4):
        top_candidates = initial_candidates[:beam_width]
        if not top_candidates or "cation_SMILES" not in top_candidates[0] or "anion_SMILES" not in top_candidates[0]:
            return beam_width, top_candidates

        cations = {
            canonicalize_smiles_for_fp_cache(item.get("cation_SMILES", ""))
            for item in top_candidates
        }
        anions = {
            canonicalize_smiles_for_fp_cache(item.get("anion_SMILES", ""))
            for item in top_candidates
        }
        cations.discard("")
        anions.discard("")

        if len(cations) < min_unique_ions or len(anions) < min_unique_ions:
            print(
                f"Initial top {beam_width} has {len(cations)} unique cations and {len(anions)} unique anions; "
                f"need at least {min_unique_ions} of each, "
                f"increasing beam_width to {expanded_beam_width}.",
                flush=True,
            )
            beam_width = expanded_beam_width
            return beam_width, initial_candidates[:beam_width]

        print(
            f"Initial top {beam_width} has {len(cations)} unique cations and {len(anions)} unique anions; "
            f"both meet the minimum {min_unique_ions}, keeping beam_width={beam_width}.",
            flush=True,
        )
        return beam_width, top_candidates

    def prepare_batch(self, prompts: List[str]):
        """
        Preprocess a batch of prompts and return a batched dict that can be fed directly into the model.
        """
        # 1. Batch tokenization.
        max_length = getattr(self.tokenizer, "model_max_length", None)
        if not isinstance(max_length, int) or max_length <= 0 or max_length > 100000:
            max_length = 512
        tokenized = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )  # The dict contains input_ids: (B, L) and attention_mask: (B, L).

        # 2. Extract SMILES strings and temperature values.
        cation_smiles, anion_smiles, solute_smiles, temp_values, props = [], [], [], [], []
        for prompt in prompts:
            # Use the existing regex patterns.
            c_match = self.pattern_cation.search(prompt)
            a_match = self.pattern_anion.search(prompt)
            s_match = self.pattern_solute.search(prompt)
            solv_match = self.pattern_solvent.search(prompt)
            t_match = self.pattern_temp.search(prompt)

            if c_match:
                c_smile = c_match.group(1).strip()
            else:
                c_smile = solv_match.group(1).strip() if solv_match else ""
            a_smile = a_match.group(1).strip() if a_match else ""
            sol_smile = s_match.group(1).strip() if s_match else ""
            temp = float(t_match.group(1).strip()) / 1000.0 if t_match else 0.0

            # Determine the property category.
            if solv_match and not c_match and not a_match and s_match and t_match:
                prop = 0
            elif not solv_match and c_match and a_match and s_match and t_match:
                prop = 1
            elif not solv_match and c_match and a_match and not s_match and t_match:
                prop = 2
            elif not solv_match and c_match and a_match and not s_match and not t_match:
                prop = 3
            else:
                prop = -1
                print(c_smile, a_smile, sol_smile, temp, "Unable to parse prompt:", prompt)
            cation_smiles.append(c_smile)
            anion_smiles.append(a_smile)
            solute_smiles.append(sol_smile)
            temp_values.append(temp)
            props.append(prop)

        # 3. Convert SMILES strings to graphs and build graph batches.
        model_dtype = next(
            (parameter.dtype for parameter in self.model.parameters() if parameter.is_floating_point()),
            torch.float32,
        )

        def smiles_list_to_batch(smiles_list):
            graphs = []
            for smi in smiles_list:
                if smi:
                    graph = smiles_to_graph(smi)
                else:
                    graph = empty_graph()
                graph.x = graph.x.to(dtype=model_dtype)
                graph.edge_attr = graph.edge_attr.to(dtype=model_dtype)
                graphs.append(graph)
            return Batch.from_data_list(graphs)

        cation_graph_batch = smiles_list_to_batch(cation_smiles)
        anion_graph_batch = smiles_list_to_batch(anion_smiles)
        solute_graph_batch = smiles_list_to_batch(solute_smiles)

        # 4. Build the final batched input dict.
        batched = {
            "input_ids":      tokenized["input_ids"],           # (B, L)
            "attention_mask": tokenized["attention_mask"],      # (B, L)
            "cation_graph":   cation_graph_batch,               # Batch
            "anion_graph":    anion_graph_batch,                # Batch
            "solute_graph":   solute_graph_batch,               # Batch
            "temp":           torch.tensor(temp_values, dtype=model_dtype)[:, None],  # (B,1)
            "property":       torch.tensor(props),                # (B,)
        }
        device = self.model.device
        for k, v in batched.items():
            if hasattr(v, "to"):
                batched[k] = v.to(device)
        return batched

    def predict_batch(self, prompts: List[str], batch_size=64):
        autocast = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if self.model.device.type == "cuda"
            else nullcontext()
        )
        with torch.no_grad(), autocast:
            all_logits = []
            batch_starts = range(0, len(prompts), batch_size)
            progress_label = f"predict batches ({len(prompts)} prompts)"
            for i in _progress_iter(batch_starts, progress_label):
                batch_prompts = prompts[i:i + batch_size]
                model_inputs = self.prepare_batch(batch_prompts)
                outputs = self.model(**model_inputs)
                logits = outputs["logits"]
                all_logits.extend(logits.squeeze(-1).detach().cpu().tolist())
        return all_logits

    def _normalization_for(self, property_name):
        if property_name in self._normalization_cache:
            return self._normalization_cache[property_name]

        path = Path(self.model.checkpoint_dir) / NORMALIZATION_FILE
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
                f"{path} contains invalid normalization statistics: mean={mean}, std={std}."
            )
        self._normalization_cache[property_name] = (mean, std)
        return mean, std

    def compute_property_averages(self, prompts: List[str], property_name: str):
        logit_list = self.predict_batch(prompts)
        mean, std = self._normalization_for(property_name)
        return [prediction * std + mean for prediction in logit_list]


    @staticmethod
    def get_molecule_properties(smiles):
        """Get the net charge, fragment count, and formal charge of each atom in a molecule."""
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None, None, None
        net_charge = Chem.GetFormalCharge(mol)
        num_fragments = len(Chem.GetMolFrags(mol, asMols=True))
        atom_charges = [atom.GetFormalCharge() for atom in mol.GetAtoms()]
        return net_charge, num_fragments, atom_charges

    @staticmethod
    def get_candidate_key(candidate):
        if 'solute_SMILES' in candidate:
            return candidate['solute_SMILES']
        else:
            return (candidate['cation_SMILES'], candidate['anion_SMILES'])

    def _local_similarity_smiles(self, query_smiles, n_records, visited_set=None):
        visited_set = visited_set or set()
        query_charge, _, _ = self.get_molecule_properties(query_smiles)
        if query_charge is None:
            return []

        if query_charge > 0:
            source_smiles = self.read_dataset_csv("local_expansion_csv")["cation_smiles"].tolist()
        elif query_charge < 0:
            source_smiles = self.read_dataset_csv("local_expansion_csv")["anion_smiles"].tolist()
        else:
            source_smiles = self.read_solute_csv()["solute_smiles"].tolist()

        query_fingerprint = get_pubchem_fingerprint(query_smiles)
        scored_smiles = []
        for smiles in source_smiles:
            smiles = find_equivalent_smiles(smiles)
            if not smiles or smiles in visited_set:
                continue
            try:
                fingerprint = get_pubchem_fingerprint(smiles)
            except Exception:
                continue
            similarity = DataStructs.FingerprintSimilarity(query_fingerprint, fingerprint)
            if similarity >= 0.4:
                scored_smiles.append((similarity, smiles))

        scored_smiles.sort(key=lambda item: item[0], reverse=True)
        return [smiles for _, smiles in scored_smiles[:n_records]]





    def get_similar_compounds_with_matching_charge(self, query_smiles, threshold=75, n_records=5, visited_set=None, function="search"):
        visited_set = visited_set or set()
        if function not in {"search", "search_in_solvation_dataset"}:
            raise ValueError(f"Unsupported similarity search function: {function}")

        if function == "search":
            try:
                job_key = query_pubchem_for_similar_compounds(query_smiles, threshold, n_records*30)
                similar_cids = check_and_download(job_key)
                similar_smiles_list = smiles_from_pubchem_cids(similar_cids)
            except Exception as e:
                print(f"PubChem query failed for {query_smiles}: {e}")
                print("Falling back to local dataset similarity.", flush=True)
                try:
                    similar_smiles_list = self._local_similarity_smiles(query_smiles, n_records, visited_set)
                except Exception as fallback_error:
                    print(f"Local similarity fallback failed for {query_smiles}: {fallback_error}", flush=True)
                    return []
        elif function == "search_in_solvation_dataset":
            query_charge, query_fragments, query_atom_charges = (
                self.get_molecule_properties(query_smiles)
            )

            if query_charge is None:
                return []

            # This candidate pool contains ions only.
            if query_charge == 0:
                return []

            query_fingerprint = get_pubchem_fingerprint(query_smiles)
            similar_smiles_list = []

            smiles_ion_df = self.read_dataset_csv(
                "local_expansion_csv"
            )

            if query_charge > 0:
                SMILES_list = smiles_ion_df[
                    "cation_smiles"
                ].tolist()
            else:
                SMILES_list = smiles_ion_df[
                    "anion_smiles"
                ].tolist()
            #similar_list = []
            for smiles in SMILES_list:
                fingerprint = get_pubchem_fingerprint(smiles)
                similarity = DataStructs.FingerprintSimilarity(query_fingerprint, fingerprint)
                #print(f"Similarity between {query_smiles} and {smiles}: {similarity}")
                #similar_list.append(similarity)
                if similarity >= 40 / 100.0:
                    similar_smiles_list.append(smiles)

        query_charge, query_fragments, query_atom_charges = self.get_molecule_properties(query_smiles)
        if query_charge is None:
            return []
        query_has_formal_charge = any(charge != 0 for charge in query_atom_charges)
        matching_smiles = []

        #print(similar_smiles_list)
        for smiles in similar_smiles_list:
            # Check whether this candidate has already been visited.
            if Chem.MolFromSmiles(smiles) is None:
                continue
            if find_equivalent_smiles(smiles) in visited_set:
                continue
            mol_charge, mol_fragments, mol_atom_charges = self.get_molecule_properties(smiles)
            if mol_charge is None or mol_atom_charges is None:
                continue
            mol_has_formal_charge = any(charge != 0 for charge in mol_atom_charges)
            if (mol_charge == query_charge and
                mol_fragments == query_fragments and
                mol_has_formal_charge == query_has_formal_charge and 
                function != "search_in_solvation_dataset"):
                smiles_list = smiles.split(".")
                # Check whether any fragment SMILES has already been visited.
                if any(smi in visited_set for smi in smiles_list):
                    continue
                # Update the visited set.
                #visited_set.update(smiles_list)
                matching_smiles.append(tuple(find_equivalent_smiles(smi) for smi in smiles_list))
            elif function == "search_in_solvation_dataset":
                matching_smiles.append(find_equivalent_smiles(smiles))

            if len(matching_smiles) >= n_records:
                break
        #print(matching_smiles)
        return matching_smiles


    @staticmethod
    def _search_function_for_dataset_mode(from_solvation_dataset):
        if from_solvation_dataset == 'split':
            return "search_in_solvation_dataset"
        if from_solvation_dataset:
            raise ValueError(f"Unsupported solvation dataset search mode: {from_solvation_dataset}")
        return "search"

    @staticmethod
    def _solute_prompt(solute, cation, anion):
        return f"solute {solute} temperature 298K cation {cation} anion {anion}"

    @staticmethod
    def _pair_candidate(solute, cation, anion):
        return {
            'cation_SMILES': cation,
            'anion_SMILES': anion,
            'prompt': MoleculeSearcher._solute_prompt(solute, cation, anion),
        }

    @staticmethod
    def _preferential_pair_candidate(solute, impurity, cation, anion):
        return {
            'cation_SMILES': cation,
            'anion_SMILES': anion,
            'prompt': [
                MoleculeSearcher._solute_prompt(solute, cation, anion),
                MoleculeSearcher._solute_prompt(impurity, cation, anion),
            ],
        }

    def _iter_candidates(self, current_candidates, label):
        for idx, candidate in enumerate(_progress_iter(current_candidates, label), start=1):
            print(f"{label}: candidate {idx}/{len(current_candidates)}", flush=True)
            yield candidate

    def _collect_new_ions(self, gen_cations, gen_anions, visited_set):
        cation_sample_expansion = []
        anion_sample_expansion = []

        for cation_tuple in gen_cations:
            for cation in cation_tuple:
                if cation and cation not in visited_set["cation_set"]:
                    cation_equiv = find_equivalent_smiles(cation)
                    visited_set["cation_set"].add(cation_equiv)
                    cation_sample_expansion.append(cation_equiv)

        for anion_tuple in gen_anions:
            for anion in anion_tuple:
                if anion and anion not in visited_set["anion_set"]:
                    anion_equiv = find_equivalent_smiles(anion)
                    visited_set["anion_set"].add(anion_equiv)
                    anion_sample_expansion.append(anion_equiv)

        return cation_sample_expansion, anion_sample_expansion

    def _expand_ion_pair_candidate(self, candidate, visited_set, beam_width, function, from_solvation_dataset=None):
        cation_smiles = candidate['cation_SMILES']
        anion_smiles = candidate['anion_SMILES']

        if isinstance(visited_set, dict):
            gen_cations = self.get_similar_compounds_with_matching_charge(
                cation_smiles,
                threshold=75,
                n_records=beam_width,
                visited_set=visited_set["cation_set"],
                function=function,
            )
            gen_anions = self.get_similar_compounds_with_matching_charge(
                anion_smiles,
                threshold=75,
                n_records=beam_width,
                visited_set=visited_set["anion_set"],
                function=function,
            )
            if from_solvation_dataset:
                gen_cations = [gen_cations]
                gen_anions = [gen_anions]
            return self._collect_new_ions(gen_cations, gen_anions, visited_set)

        visited_set_split = {"cation_set": set(), "anion_set": set()}
        visited_set_split["cation_set"], visited_set_split["anion_set"] = split_ionic_smiles(list(visited_set))
        gen_cations = self.get_similar_compounds_with_matching_charge(
            cation_smiles,
            threshold=75,
            n_records=beam_width,
            visited_set=visited_set_split["cation_set"],
            function=function,
        )
        gen_anions = self.get_similar_compounds_with_matching_charge(
            anion_smiles,
            threshold=75,
            n_records=beam_width,
            visited_set=visited_set_split["anion_set"],
            function=function,
        )
        if from_solvation_dataset:
            gen_ils = [build_all_combinations(gen_cations, gen_anions)]
        else:
            gen_cations_list = [ca[0] for ca in gen_cations]
            gen_anions_list = [an[0] for an in gen_anions]
            gen_ils = [build_all_combinations(gen_cations_list, gen_anions_list)]

        il_sample_expansion = []
        for il_tuple in gen_ils:
            for il in il_tuple:
                if il and il not in visited_set:
                    il_equiv = find_equivalent_smiles(il)
                    visited_set.add(il)
                    il_sample_expansion.append(il)

        return split_ionic_smiles(il_sample_expansion)

    def _build_pair_expansions(self, cations, anions, solute, impurity=None, pair_by_position=False):
        expansions = []
        pairs = zip(cations, anions) if pair_by_position else product(cations, anions)
        for cation, anion in pairs:
            if impurity:
                expansions.append(self._preferential_pair_candidate(solute, impurity, cation, anion))
            else:
                expansions.append(self._pair_candidate(solute, cation, anion))
        return expansions

    @staticmethod
    def _normalize_text(value):
        return str(value).strip() if value is not None else ""

    @staticmethod
    def _canonicalize_optional_smiles(smiles):
        smiles = MoleculeSearcher._normalize_text(smiles)
        if not smiles:
            return ""
        return find_equivalent_smiles(smiles) or ""

    @staticmethod
    def _sort_reverse_for_goal(max_or_min):
        if max_or_min.lower() not in ['max', 'min']:
            raise ValueError("Max_or_Min should be 'Max' or 'Min'.")
        return False if max_or_min.lower() == 'min' else True

    def _score_and_rank_candidates(self, initial_candidates, property_name, sort_reverse):
        predictions = self.compute_property_averages([item['prompt'] for item in initial_candidates], property_name)
        for item, pred in zip(initial_candidates, predictions):
            item['prediction'] = pred
        initial_candidates.sort(key=lambda x: x['prediction'], reverse=sort_reverse)
        return initial_candidates

    def _build_initial_solute_candidates(self, cation_smiles, anion_smiles):
        solute_df = self.read_solute_csv()
        return [
            {
                'solute_SMILES': solute,
                'prompt': self._solute_prompt(solute, cation_smiles, anion_smiles),
            }
            for solute in solute_df['solute_smiles'].tolist()
        ]

    def _load_ion_pair_df(self, from_solvation_dataset):
        dataset_key = "initial_solvation_csv" if from_solvation_dataset else "local_expansion_csv"
        return self.read_dataset_csv(dataset_key)

    def _build_initial_ion_pair_candidates(self, solute_smiles, from_solvation_dataset):
        ion_df = self._load_ion_pair_df(from_solvation_dataset)
        return [
            self._pair_candidate(solute_smiles, cation, anion)
            for cation, anion in zip(ion_df["cation_smiles"].tolist(), ion_df["anion_smiles"].tolist())
        ]

    def _prepare_initial_beam(self, initial_candidates, property_name, sort_reverse, beam_width):
        if not initial_candidates:
            raise ValueError(
                f"The {self.dataset_profile!r} candidate pool produced no initial candidates."
            )
        initial_candidates = self._score_and_rank_candidates(initial_candidates, property_name, sort_reverse)
        return initial_candidates, initial_candidates[:beam_width]

    def _format_candidate_results(self, candidates, sort_reverse, key_fn, row_fn, top_n):
        unique_results = {}
        for item in candidates:
            key = key_fn(item)
            prediction = item['prediction']
            if (
                key not in unique_results
                or (sort_reverse and prediction > unique_results[key])
                or (not sort_reverse and prediction < unique_results[key])
            ):
                unique_results[key] = prediction

        sorted_unique_results = sorted(unique_results.items(), key=lambda x: x[1], reverse=sort_reverse)
        return [row_fn(key, pred) for key, pred in sorted_unique_results[:top_n]]

    def _format_solute_search_results(self, top_initial_results, first_round_candidates, all_candidates, sort_reverse, top_n):
        row_fn = lambda smi, pred: {'solute_SMILES': smi, 'prediction': f"{pred:.4g}kcal/mol"}
        key_fn = lambda item: item['solute_SMILES']
        return (
            [row_fn(item['solute_SMILES'], item['prediction']) for item in top_initial_results[:top_n]],
            [row_fn(item['solute_SMILES'], item['prediction']) for item in first_round_candidates[:top_n]],
            self._format_candidate_results(all_candidates, sort_reverse, key_fn, row_fn, top_n),
        )

    def _format_ion_pair_search_results(self, top_initial_results, first_round_candidates, all_candidates, sort_reverse, top_n):
        row_fn = lambda pair, pred: {'cation': pair[0], 'anion': pair[1], 'prediction': f"{pred:.4g}kcal/mol"}
        key_fn = lambda item: (item['cation_SMILES'], item['anion_SMILES'])
        initial_top = [
            row_fn((item['cation_SMILES'], item['anion_SMILES']), item['prediction'])
            for item in top_initial_results[:top_n]
        ]
        first_round_top = [
            row_fn((item['cation_SMILES'], item['anion_SMILES']), item['prediction'])
            for item in first_round_candidates[:top_n]
        ]
        expanded_top = self._format_candidate_results(all_candidates, sort_reverse, key_fn, row_fn, top_n)
        return initial_top, first_round_top, expanded_top





    def expand_function(self, current_candidates, visited_set, beam_width, smiles_dict, from_solvation_dataset=None, progress_label=None):
        """
        Expand candidates using PubChem search or local solvation-dataset search.
        """
        search_function = self._search_function_for_dataset_mode(from_solvation_dataset)

        def expand_solute_candidates():
            cation = smiles_dict["cation_SMILES"]
            anion = smiles_dict["anion_SMILES"]

            def task(candidate, function):
                expansions = []
                gen_solutes = self.get_similar_compounds_with_matching_charge(
                    candidate['solute_SMILES'],
                    threshold=75,
                    n_records=beam_width,
                    visited_set=visited_set,
                    function=function,
                )
                for smi_tuple in gen_solutes:
                    for smi in smi_tuple:
                        solute = find_equivalent_smiles(smi)
                        if solute and solute not in visited_set:
                            visited_set.add(solute)
                            expansions.append({
                                'solute_SMILES': solute,
                                'prompt': self._solute_prompt(solute, cation, anion),
                            })
                return expansions

            expansions = []
            label = progress_label or "expand solutes"
            for candidate in self._iter_candidates(current_candidates, label):
                expansions.extend(task(candidate, search_function))

            return expansions

        def expand_pair_candidates(solute, impurity=None, label=None):
            cations = []
            anions = []
            label = label or "expand cation/anion pairs"

            for candidate in self._iter_candidates(current_candidates, label):
                gen_cations, gen_anions = self._expand_ion_pair_candidate(
                    candidate,
                    visited_set,
                    beam_width,
                    search_function,
                    from_solvation_dataset=from_solvation_dataset,
                )
                cations.extend(gen_cations)
                anions.extend(gen_anions)

            return self._build_pair_expansions(
                cations,
                anions,
                solute,
                impurity=impurity,
            )

        has_cation = bool(smiles_dict.get("cation_SMILES"))
        has_anion = bool(smiles_dict.get("anion_SMILES"))
        has_solute = bool(smiles_dict.get("solute_SMILES"))
        has_impurity = bool(smiles_dict.get("impurity_SMILES"))

        if has_cation and has_anion and not has_solute and not has_impurity:
            return expand_solute_candidates()

        if has_solute and not has_impurity and not has_cation and not has_anion:
            return expand_pair_candidates(
                smiles_dict["solute_SMILES"],
                label=progress_label or "expand cation/anion pairs",
            )

        if has_solute and has_impurity and not has_cation and not has_anion:
            return expand_pair_candidates(
                smiles_dict["solute_SMILES"],
                impurity=smiles_dict["impurity_SMILES"],
                label=progress_label or "expand preferential cation/anion pairs",
            )

        return []





    def beam_search(self, initial_candidates, depth=3, beam_width=5, sort_reverse=True, property_name="solvation", smiles_dict={}, from_solvation_dataset=None):
        current_candidates = initial_candidates.copy()
        all_candidates = initial_candidates.copy()
        first_round_candidates = current_candidates.copy()

        if smiles_dict.get("cation_SMILES") and smiles_dict.get("anion_SMILES") and not smiles_dict.get("solute_SMILES"):
            visited_set = set()
            for candidate in initial_candidates:
                key = self.get_candidate_key(candidate)
                visited_set.add(key)

        elif smiles_dict.get("solute_SMILES") and not smiles_dict.get("cation_SMILES") and not smiles_dict.get("anion_SMILES"):
            visited_set = {"cation_set": set(), "anion_set": set()}
            for candidate in initial_candidates:
                key = self.get_candidate_key(candidate)
                visited_set["cation_set"].add(key[0])
                visited_set["anion_set"].add(key[1])

        if from_solvation_dataset:
            if from_solvation_dataset != 'split':
                raise ValueError(f"Unsupported solvation dataset search mode: {from_solvation_dataset}")
            print(
                f"Search within the {self.dataset_profile!r} local candidate pool",
                flush=True,
            )
            for i in range(depth):
                print("\ndepth:", i, flush=True)
                expanded_candidates = []
                #print("Current candidates:", current_candidates)
                expansions = self.expand_function(
                    current_candidates,
                    visited_set,
                    beam_width,
                    smiles_dict,
                    from_solvation_dataset=from_solvation_dataset,
                    progress_label=f"dataset depth {i + 1}/{depth}",
                )
                #print("Expansions:", expansions)
                expanded_candidates.extend(expansions)
                print(f"dataset depth {i + 1}/{depth}: expanded {len(expanded_candidates)} candidates", flush=True)
                if not expanded_candidates:
                    break
                #print(expanded_candidates)
                if isinstance(expanded_candidates[0]['prompt'], list):
                    prompts_solute_list = [item['prompt'][0] for item in expanded_candidates]
                    prompts_impurity_list = [item['prompt'][1] for item in expanded_candidates]
                    print(f"dataset depth {i + 1}/{depth}: predicting solute prompts", flush=True)
                    predictions_solute = self.compute_property_averages(prompts_solute_list, property_name)
                    print(f"dataset depth {i + 1}/{depth}: predicting impurity prompts", flush=True)
                    predictions_impurity = self.compute_property_averages(prompts_impurity_list, property_name)
                    predictions = [solute - impurity for solute, impurity in zip(predictions_solute, predictions_impurity)]
                else:
                    prompts = [item['prompt'] for item in expanded_candidates]
                    print(f"dataset depth {i + 1}/{depth}: predicting {len(prompts)} prompts", flush=True)
                    predictions = self.compute_property_averages(prompts, property_name)
                for item, pred in zip(expanded_candidates, predictions):
                    item['prediction'] = pred
                current_candidates.extend(expanded_candidates)
                current_candidates.sort(key=lambda x: x['prediction'], reverse=sort_reverse)
                # Remove duplicates and keep the top beam_width candidates.
                unique_candidates = []
                seen = set()
                for item in current_candidates:
                    key = self.get_candidate_key(item)
                    if key not in seen:
                        seen.add(key)
                        unique_candidates.append(item)
                    if len(unique_candidates) >= beam_width:
                        break
                current_candidates = unique_candidates
                all_candidates.extend(current_candidates)
            first_round_candidates = current_candidates.copy()


        print("Search in PubChem", flush=True)
        for i in range(depth):
            print("\ndepth:", i, flush=True)
            expanded_candidates = []
            expansions = self.expand_function(
                current_candidates,
                visited_set,
                beam_width,
                smiles_dict,
                progress_label=f"PubChem depth {i + 1}/{depth}",
            )
            expanded_candidates.extend(expansions)
            if not expanded_candidates:
                break
            print(f"PubChem depth {i + 1}/{depth}: expanded {len(expanded_candidates)} candidates", flush=True)
            #print(expanded_candidates)
            if isinstance(expanded_candidates[0]['prompt'], list):
                prompts_solute_list = [item['prompt'][0] for item in expanded_candidates]
                prompts_impurity_list = [item['prompt'][1] for item in expanded_candidates]
                print(f"PubChem depth {i + 1}/{depth}: predicting solute prompts", flush=True)
                predictions_solute = self.compute_property_averages(prompts_solute_list, property_name)
                print(f"PubChem depth {i + 1}/{depth}: predicting impurity prompts", flush=True)
                predictions_impurity = self.compute_property_averages(prompts_impurity_list, property_name)
                predictions = [solute - impurity for solute, impurity in zip(predictions_solute, predictions_impurity)]
            else:
                prompts = [item['prompt'] for item in expanded_candidates]
                print(f"PubChem depth {i + 1}/{depth}: predicting {len(prompts)} prompts", flush=True)
                predictions = self.compute_property_averages(prompts, property_name)
            for item, pred in zip(expanded_candidates, predictions):
                item['prediction'] = pred
            current_candidates.extend(expanded_candidates)
            current_candidates.sort(key=lambda x: x['prediction'], reverse=sort_reverse)
            # Remove duplicates and keep the top beam_width candidates.
            unique_candidates = []
            seen = set()
            for item in current_candidates:
                key = self.get_candidate_key(item)
                if key not in seen:
                    seen.add(key)
                    unique_candidates.append(item)
                if len(unique_candidates) >= beam_width:
                    break
            current_candidates = unique_candidates
            all_candidates.extend(current_candidates)
            if i == 0 and not from_solvation_dataset:
                # If this is the first round and the search did not start from the solvation dataset,
                # keep a copy of the current candidates.
                first_round_candidates = current_candidates.copy()

        return first_round_candidates, all_candidates




    def find_solvation_transfer_energy(self, property_string="", cation_SMILES="", anion_SMILES="", solute_SMILES="", Max_or_Min="", from_solvation_dataset="split"):
        top_n = 5
        beam_depth = 2
        beam_width = 5

        property_string = self._normalize_text(property_string)
        Max_or_Min = self._normalize_text(Max_or_Min)
        cation_SMILES = self._canonicalize_optional_smiles(cation_SMILES)
        anion_SMILES = self._canonicalize_optional_smiles(anion_SMILES)
        solute_SMILES = self._canonicalize_optional_smiles(solute_SMILES)

        self.model = init_model(self.tokenizer, property_string)
        self.set_dataset_profile(DEFAULT_DATASET_PROFILE)
        sort_reverse = self._sort_reverse_for_goal(Max_or_Min)

        search_solute = bool(cation_SMILES and anion_SMILES and not solute_SMILES)
        search_ion_pair = bool(solute_SMILES and not cation_SMILES and not anion_SMILES)
        if not (search_solute or search_ion_pair):
            raise ValueError("Please provide both cation and anion SMILES, or only solute SMILES.")

        if search_solute:
            initial_candidates = self._build_initial_solute_candidates(cation_SMILES, anion_SMILES)
        else:
            initial_candidates = self._build_initial_ion_pair_candidates(solute_SMILES, from_solvation_dataset)

        initial_candidates, top_initial_results = self._prepare_initial_beam(
            initial_candidates,
            property_string,
            sort_reverse,
            beam_width,
        )

        if search_ion_pair and from_solvation_dataset:
            beam_width, top_initial_results = self.adjust_beam_width_for_initial_diversity(
                initial_candidates,
                beam_width,
                expanded_beam_width=10,
                min_unique_ions=4,
            )

        if search_ion_pair and self.should_switch_to_new_dataset(top_initial_results):
            print(
                "Switching from the primary to the secondary candidate profile "
                "and rebuilding the initial beam.",
                flush=True,
            )
            self.set_dataset_profile(SECONDARY_DATASET_PROFILE)
            initial_candidates = self._build_initial_ion_pair_candidates(solute_SMILES, from_solvation_dataset)
            initial_candidates, top_initial_results = self._prepare_initial_beam(
                initial_candidates,
                property_string,
                sort_reverse,
                beam_width,
            )

        smiles_dict = {
            "cation_SMILES": cation_SMILES,
            "anion_SMILES": anion_SMILES,
            "solute_SMILES": solute_SMILES,
        }
        first_round_candidates, all_candidates = self.beam_search(
            top_initial_results,
            depth=beam_depth,
            beam_width=beam_width,
            sort_reverse=sort_reverse,
            property_name=property_string,
            smiles_dict=smiles_dict,
            from_solvation_dataset=from_solvation_dataset,
        )

        if search_solute:
            return self._format_solute_search_results(
                top_initial_results,
                first_round_candidates,
                all_candidates,
                sort_reverse,
                top_n,
            )
        return self._format_ion_pair_search_results(
            top_initial_results,
            first_round_candidates,
            all_candidates,
            sort_reverse,
            top_n,
        )




    def find_preferential_adsorption_energy(self, property_string="", cation_SMILES="", anion_SMILES="", solute_SMILES="", impurity_SMILES="", Max_or_Min="", from_solvation_dataset=None):

        top_n = 5
        beam_depth = 2  # Search depth.
        beam_width = 5  # Beam search width.

        property_string = self._normalize_text(property_string)
        Max_or_Min = self._normalize_text(Max_or_Min)
        cation_SMILES = self._canonicalize_optional_smiles(cation_SMILES)
        anion_SMILES = self._canonicalize_optional_smiles(anion_SMILES)
        solute_SMILES = self._canonicalize_optional_smiles(solute_SMILES)
        impurity_SMILES = self._canonicalize_optional_smiles(impurity_SMILES)
        self.model = init_model(self.tokenizer,property_string)
        self.set_dataset_profile(DEFAULT_DATASET_PROFILE)
        sort_reverse = self._sort_reverse_for_goal(Max_or_Min)

        # Solute and impurity SMILES are provided, but cation and anion SMILES are not.
        # Load the ionic SMILES CSV file.
        if from_solvation_dataset:
            ion_df = self.read_dataset_csv("initial_solvation_csv")
        else:
            ion_df = self.read_dataset_csv("local_expansion_csv")
        cation_SMILES_list = ion_df["cation_smiles"].tolist()
        anion_SMILES_list = ion_df['anion_smiles'].tolist()  # Adjust the index according to the dataset.

        # Build the initial combinations.
        cation_anion_pairs = list(zip(cation_SMILES_list, anion_SMILES_list))

        # Build the initial candidates.
        initial_candidates = []
        for cation, anion in cation_anion_pairs:
                prompt = [(f"solute {solute_SMILES} temperature 298K cation {cation} anion {anion}"),
                          (f"solute {impurity_SMILES} temperature 298K cation {cation} anion {anion}")]
                #print(f"Prompt: {prompt}")
                initial_candidates.append({'cation_SMILES': cation, 'anion_SMILES': anion, 'prompt': prompt})


        # Predict the initial candidates.
        predictions_solute = self.compute_property_averages([item['prompt'][0] for item in initial_candidates], property_string)
        predictions_impurity = self.compute_property_averages([item['prompt'][1] for item in initial_candidates], property_string)
        predictions = [solute - impurity for solute, impurity in zip(predictions_solute, predictions_impurity)]
        for item, pred in zip(initial_candidates, predictions):
            item['prediction'] = pred

        # Sort the initial results by prediction value.
        initial_candidates.sort(key=lambda x: x['prediction'], reverse=sort_reverse)
        top_initial_results = initial_candidates[:beam_width]



        smiles_dict = {"cation_SMILES": cation_SMILES, "anion_SMILES": anion_SMILES, "solute_SMILES": solute_SMILES, "impurity_SMILES": impurity_SMILES}
        # Run beam search.
        first_round_candidates, all_candidates = self.beam_search(top_initial_results, depth=beam_depth, beam_width=beam_width, sort_reverse=sort_reverse, property_name=property_string, smiles_dict=smiles_dict, from_solvation_dataset=from_solvation_dataset)

        if solute_SMILES and impurity_SMILES and not cation_SMILES and not anion_SMILES:
            # Select the final top_n results from all candidates.
            unique_results = {}
            for item in all_candidates:
                key = (item['cation_SMILES'], item['anion_SMILES'])
                if key not in unique_results or (sort_reverse and item['prediction'] > unique_results[key]) or (not sort_reverse and item['prediction'] < unique_results[key]):
                    unique_results[key] = item['prediction']

            # Convert to a list and sort.
            sorted_unique_results = sorted(unique_results.items(), key=lambda x: x[1], reverse=sort_reverse)
            top_expanded_results = [{'cation': cation, 'anion': anion, 'prediction': f"{pred:.4g}kcal/mol"} for (cation, anion), pred in sorted_unique_results[:top_n]]

            # Extract the top_n initial results without prompts.
            initial_top_results = [{'cation': item['cation_SMILES'], 'anion': item['anion_SMILES'], 'prediction': f"{item['prediction']:.4g}kcal/mol"} for item in top_initial_results]

            # Extract the top_n first-round results without prompts.
            first_round_top_results = [{'cation': item['cation_SMILES'], 'anion': item['anion_SMILES'], 'prediction': f"{item['prediction']:.4g}kcal/mol"} for item in first_round_candidates]

        else:
            raise ValueError("Please provide the SMILES for both the cation and anion, or only the SMILES for the solute.")

        # Get the final top_n results.
        final_initial_top = initial_top_results[:top_n]
        final_expanded_top = top_expanded_results[:top_n]
        final_first_round_top_results = first_round_top_results[:top_n]
        #print(f"final_initial_top: {final_initial_top}")
        return final_initial_top, final_first_round_top_results, final_expanded_top     
