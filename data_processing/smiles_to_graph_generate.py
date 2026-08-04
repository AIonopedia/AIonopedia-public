"""Reproduce the molecular graph preprocessing used during pretraining.

The four source CSV files are private and are intentionally not distributed
with this repository. Each file must contain exactly one column named
``smiles``. Duplicate molecules across the four files are processed once. The
generated graph dictionary is an intermediate private artifact and is not
distributed with the released pretrained checkpoints.

Every output value is a ``torch_geometric.data.Data`` object containing:

* ``x``: node features with shape ``(num_nodes, 35)`` and dtype float32;
* ``edge_index``: directed COO edges with shape ``(2, num_edges)``;
* ``edge_attr``: 11 edge features with shape ``(num_edges, 11)``.

Zero-edge molecules use shapes ``(2, 0)`` and ``(0, 11)``, which is the fix
represented by the ``smiles_to_graph_new_fixed.pkl`` filename. Generation
never overwrites an existing output file. ``--verify-against`` recomputes and
compares every graph with an existing dictionary without writing anything.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import pickle
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from rdkit import Chem
from torch_geometric.data import Data
from tqdm import tqdm


DEFAULT_SOURCE_DIR = Path("pretrain")
DEFAULT_OUTPUT = Path("pretrain_newver") / "smiles_to_graph_new_fixed.pkl"

SOURCE_FILES = {
    "cation": "pretrain_cation_smiles.csv",
    "anion": "pretrain_anion_smiles.csv",
    "solute": "pretrain_solute_smiles.csv",
    "organic_solvent": "pretrain_organic_solvent_smiles.csv",
}

NODE_FEATURE_DIMENSION = 35
EDGE_FEATURE_DIMENSION = 11

# The original pretraining pipeline used 17 symbol buckets. Historically,
# every unlisted element shared the final bucket with Te. Retaining that
# encoding keeps this preprocessing consistent with the released pretrained
# checkpoints.
ATOM_SYMBOL_BUCKETS = (
    "C",
    "H",
    "O",
    "N",
    "S",
    "Cl",
    "F",
    "Br",
    "P",
    "I",
    "B",
    "Sn",
    "Se",
    "Si",
    "Hg",
    "Ge",
    "Te_or_other",
)

HYBRIDIZATION_BUCKETS = (
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
)

BOND_TYPE_BUCKETS = (
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
)

BOND_STEREO_BUCKETS = (
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOE,
    Chem.rdchem.BondStereo.STEREOCIS,
    Chem.rdchem.BondStereo.STEREOTRANS,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=DEFAULT_SOURCE_DIR,
        help="Directory containing the four private one-column SMILES CSV files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=(
            "Output PKL path. Defaults to "
            "pretrain_newver/smiles_to_graph_new_fixed.pkl."
        ),
    )
    parser.add_argument(
        "--verify-against",
        type=Path,
        default=None,
        metavar="PKL",
        help=(
            "Recompute and compare with an existing graph dictionary. "
            "This mode does not write any files."
        ),
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress bars.",
    )
    return parser.parse_args()


def load_smiles_dataframe(path: Path) -> list[str]:
    # keep_default_na=False prevents valid strings such as "NA" from being
    # converted to missing values.
    #
    # Reproducibility note: a newly designed loader would usually normalize
    # surrounding whitespace before duplicate checks and dictionary-key
    # construction. This loader intentionally preserves the source strings
    # exactly so regenerated keys remain compatible with the released source
    # data and graph-dictionary layout.
    dataframe = pd.read_csv(path, dtype={"smiles": str}, keep_default_na=False)
    if list(dataframe.columns) != ["smiles"]:
        raise ValueError(
            f"Expected exactly one column named 'smiles' in {path}, "
            f"got {list(dataframe.columns)}"
        )
    if dataframe.empty:
        raise ValueError(f"Expected at least one SMILES row in {path}")

    smiles_column = dataframe["smiles"]
    missing_count = int(smiles_column.isna().sum())
    if missing_count:
        raise ValueError(f"Found {missing_count} missing SMILES values in {path}")

    empty_count = int((smiles_column == "").sum())
    if empty_count:
        raise ValueError(f"Found {empty_count} empty SMILES values in {path}")

    non_string_count = int(
        sum(not isinstance(smiles, str) for smiles in smiles_column)
    )
    if non_string_count:
        raise TypeError(f"Found {non_string_count} non-string SMILES values in {path}")

    duplicate_count = int(smiles_column.duplicated().sum())
    if duplicate_count:
        raise ValueError(f"Found {duplicate_count} duplicate SMILES values in {path}")
    return smiles_column.tolist()


def load_unique_smiles(source_dir: Path) -> list[str]:
    paths = {role: source_dir / filename for role, filename in SOURCE_FILES.items()}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required source files not found: {missing}")

    role_smiles: dict[str, list[str]] = {}
    for role, path in paths.items():
        values = load_smiles_dataframe(path)
        role_smiles[role] = values
        print(f"Loaded {role}: {len(values):,} SMILES")

    # dict.fromkeys gives a deterministic first-seen union, unlike list(set(...)).
    return list(
        dict.fromkeys(
            smiles
            for role in SOURCE_FILES
            for smiles in role_smiles[role]
        )
    )


def one_hot_with_last_bucket_fallback(
    value: Any,
    allowable_values: tuple[Any, ...],
) -> list[bool]:
    if value not in allowable_values:
        value = allowable_values[-1]
    return [value == candidate for candidate in allowable_values]


def atom_symbol_features(symbol: str) -> list[bool]:
    if symbol in ATOM_SYMBOL_BUCKETS[:-1]:
        bucket = symbol
    else:
        bucket = ATOM_SYMBOL_BUCKETS[-1]
    return [bucket == candidate for candidate in ATOM_SYMBOL_BUCKETS]


def bond_to_features(bond: Chem.Bond) -> torch.Tensor:
    bond_type = one_hot_with_last_bucket_fallback(
        bond.GetBondType(), BOND_TYPE_BUCKETS
    )
    bond_stereo = one_hot_with_last_bucket_fallback(
        bond.GetStereo(), BOND_STEREO_BUCKETS
    )
    return torch.tensor(
        bond_type
        + bond_stereo
        + [bond.GetIsConjugated(), bond.IsInRing()],
        dtype=torch.float32,
    )


def atom_to_features(
    atom: Chem.Atom,
    atom_index: int,
    ring_info: Chem.RingInfo,
    hydrogen_donor_match: list[tuple[int, ...]],
    hydrogen_acceptor_match: list[tuple[int, ...]],
) -> torch.Tensor:
    features: list[bool | int] = []
    features.extend(atom_symbol_features(atom.GetSymbol()))
    features.append(atom.GetDegree())
    features.extend(
        one_hot_with_last_bucket_fallback(
            atom.GetHybridization(), HYBRIDIZATION_BUCKETS
        )
    )
    features.append(atom.GetImplicitValence())
    features.append(atom.GetIsAromatic())
    features.extend(
        ring_info.IsAtomInRingOfSize(atom_index, ring_size)
        for ring_size in range(3, 9)
    )

    features.append(atom_index in hydrogen_donor_match)
    features.append(atom_index in hydrogen_acceptor_match)
    # GetSubstructMatches() returns one-element tuples such as ``(atom_index,)``,
    # but the historical code tests whether the integer ``atom_index`` is in a
    # list of those tuples. Both membership tests are therefore always False,
    # making the following the equivalent checkpoint-compatible shortcut.
    # We intentionally retain the historical executable code so this script
    # follows the same graph preprocessing used during pretraining. The graph
    # dictionary itself is private and is not released. Correcting this test
    # would change many node-feature vectors, substantially altering the
    # pretraining inputs; the released pretrained weights would then no longer
    # match this preprocessing and could not be used as intended. Such a fix
    # therefore requires a new preprocessing version and newly pretrained
    # weights.
    # features.extend([False, False])
    features.append(atom.GetFormalCharge())
    return torch.tensor(features, dtype=torch.float32)


def smiles_to_graph(smiles: str) -> Data:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles!r}")
    if molecule.GetNumAtoms() == 0:
        raise ValueError(f"SMILES contains no atoms: {smiles!r}")

    Chem.AssignStereochemistry(molecule)

    acceptor_smarts_one = (
        '[!$([#1,#6,F,Cl,Br,I,o,s,nX3,#7v5,#15v5,#16v4,#16v6,*+1,*+2,*+3])]'
    )
    acceptor_smarts_two = (
        "[$([O,S;H1;v2;!$(*-*=[O,N,P,S])]),$([O,S;H0;v2]),$([O,S;-]),"
        "$([N;v3;!$(N-*=[O,N,P,S])]),n&H0&+0,"
        "$([o,s;+0;!$([o,s]:n);!$([o,s]:c:n)])]"
    )
    donor_smarts_one = "[$([N;!H0;v3,v4&+1]),$([O,S;H1;+0]),n&H1&+0]"
    donor_smarts_two = "[!$([#6,H0,-,-2,-3]),$([!H0;#7,#8,#9])]"

    hydrogen_donor_one = Chem.MolFromSmarts(donor_smarts_one)
    hydrogen_donor_two = Chem.MolFromSmarts(donor_smarts_two)
    hydrogen_acceptor_one = Chem.MolFromSmarts(acceptor_smarts_one)
    hydrogen_acceptor_two = Chem.MolFromSmarts(acceptor_smarts_two)

    hydrogen_donor_match_one = molecule.GetSubstructMatches(hydrogen_donor_one)
    hydrogen_donor_match_two = molecule.GetSubstructMatches(hydrogen_donor_two)
    hydrogen_donor_match = []
    hydrogen_donor_match.extend(hydrogen_donor_match_one)
    hydrogen_donor_match.extend(hydrogen_donor_match_two)
    hydrogen_donor_match = list(set(hydrogen_donor_match))

    hydrogen_acceptor_match_one = molecule.GetSubstructMatches(hydrogen_acceptor_one)
    hydrogen_acceptor_match_two = molecule.GetSubstructMatches(hydrogen_acceptor_two)
    hydrogen_acceptor_match = []
    hydrogen_acceptor_match.extend(hydrogen_acceptor_match_one)
    hydrogen_acceptor_match.extend(hydrogen_acceptor_match_two)
    hydrogen_acceptor_match = list(set(hydrogen_acceptor_match))

    ring_info = molecule.GetRingInfo()

    node_features = []
    for atom_index, atom in enumerate(molecule.GetAtoms()):
        atomic_number = torch.tensor([atom.GetAtomicNum()], dtype=torch.float32)
        descriptor_features = atom_to_features(
            atom,
            atom_index,
            ring_info,
            hydrogen_donor_match,
            hydrogen_acceptor_match,
        )
        node_features.append(torch.cat((atomic_number, descriptor_features)))
    x = torch.stack(node_features)

    edges: list[list[int]] = []
    edge_features: list[torch.Tensor] = []
    for bond in molecule.GetBonds():
        begin = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        features = bond_to_features(bond)
        edges.extend(([begin, end], [end, begin]))
        edge_features.extend((features, features))

    if edges:
        edge_index = torch.tensor(edges, dtype=torch.int64).t().contiguous()
        edge_attr = torch.stack(edge_features)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.int64)
        edge_attr = torch.empty((0, EDGE_FEATURE_DIMENSION), dtype=torch.float32)

    graph = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    validate_graph(smiles, graph)
    return graph


def validate_graph(smiles: str, graph: Data) -> None:
    if set(graph.keys()) != {"x", "edge_index", "edge_attr"}:
        raise ValueError(f"Unexpected graph fields for {smiles!r}: {graph.keys()}")
    if graph.x.ndim != 2 or graph.x.shape[1] != NODE_FEATURE_DIMENSION:
        raise ValueError(f"Invalid node feature shape for {smiles!r}: {graph.x.shape}")
    if graph.x.dtype != torch.float32:
        raise TypeError(f"Invalid node feature dtype for {smiles!r}: {graph.x.dtype}")
    if graph.edge_index.ndim != 2 or graph.edge_index.shape[0] != 2:
        raise ValueError(f"Invalid edge_index shape for {smiles!r}: {graph.edge_index.shape}")
    if graph.edge_index.dtype != torch.int64:
        raise TypeError(f"Invalid edge_index dtype for {smiles!r}: {graph.edge_index.dtype}")
    if graph.edge_attr.ndim != 2 or graph.edge_attr.shape[1] != EDGE_FEATURE_DIMENSION:
        raise ValueError(f"Invalid edge_attr shape for {smiles!r}: {graph.edge_attr.shape}")
    if graph.edge_attr.dtype != torch.float32:
        raise TypeError(f"Invalid edge_attr dtype for {smiles!r}: {graph.edge_attr.dtype}")
    if graph.edge_index.shape[1] != graph.edge_attr.shape[0]:
        raise ValueError(
            f"Edge count mismatch for {smiles!r}: edge_index has "
            f"{graph.edge_index.shape[1]}, edge_attr has {graph.edge_attr.shape[0]}"
        )
    if graph.edge_index.numel() and (
        int(graph.edge_index.min()) < 0
        or int(graph.edge_index.max()) >= graph.x.shape[0]
    ):
        raise ValueError(f"Out-of-range edge index for {smiles!r}")
    if not torch.isfinite(graph.x.float()).all():
        raise ValueError(f"Non-finite node feature for {smiles!r}")
    if not torch.isfinite(graph.edge_attr).all():
        raise ValueError(f"Non-finite edge feature for {smiles!r}")


def tensor_signature(tensor: torch.Tensor) -> tuple[tuple[int, ...], str, str]:
    contiguous = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256(contiguous.numpy().tobytes()).hexdigest()
    return tuple(contiguous.shape), str(contiguous.dtype), digest


def graph_signature(graph: Data) -> dict[str, tuple[tuple[int, ...], str, str]]:
    return {
        "x": tensor_signature(graph.x),
        "edge_index": tensor_signature(graph.edge_index),
        "edge_attr": tensor_signature(graph.edge_attr),
    }


def load_reference_signatures(
    path: Path,
) -> dict[str, dict[str, tuple[tuple[int, ...], str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Verification dictionary not found: {path}")
    with path.open("rb") as file:
        mapping = pickle.load(file)
    if not isinstance(mapping, Mapping) or not mapping:
        raise TypeError(f"Expected a non-empty graph mapping in {path}")

    signatures = {}
    for smiles, graph in mapping.items():
        if not isinstance(smiles, str) or not isinstance(graph, Data):
            raise TypeError(f"Unexpected entry in verification dictionary {path}")
        validate_graph(smiles, graph)
        signatures[smiles] = graph_signature(graph)
    del mapping
    gc.collect()
    return signatures


def verify_graphs(
    smiles_values: list[str],
    reference_path: Path,
    show_progress: bool,
) -> None:
    reference = load_reference_signatures(reference_path)
    source_keys = set(smiles_values)
    reference_keys = set(reference)
    missing = reference_keys - source_keys
    extra = source_keys - reference_keys
    if missing or extra:
        raise ValueError(
            f"Graph key mismatch: {len(missing)} missing and {len(extra)} extra keys"
        )

    mismatches: list[tuple[str, list[str]]] = []
    for smiles in tqdm(
        smiles_values,
        desc="Verifying molecular graphs",
        disable=not show_progress,
    ):
        actual = graph_signature(smiles_to_graph(smiles))
        expected = reference[smiles]
        differing_fields = [field for field in actual if actual[field] != expected[field]]
        if differing_fields:
            mismatches.append((smiles, differing_fields))

    if mismatches:
        raise ValueError(
            f"Verification failed for {len(mismatches):,} graphs; "
            f"sample: {mismatches[:5]}"
        )
    print(
        f"Verification passed: all {len(smiles_values):,} graph objects match "
        "exactly. No files were written."
    )


def build_graph_dictionary(
    smiles_values: Iterable[str],
    show_progress: bool,
) -> dict[str, Data]:
    return {
        smiles: smiles_to_graph(smiles)
        for smiles in tqdm(
            smiles_values,
            desc="Generating molecular graphs",
            disable=not show_progress,
        )
    }


def save_exclusively(graphs: Mapping[str, Data], output_path: Path) -> None:
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    created_output = False
    try:
        with output_path.open("xb") as file:
            created_output = True
            pickle.dump(dict(graphs), file, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        if created_output:
            output_path.unlink(missing_ok=True)
        raise
    print(f"Saved {len(graphs):,} molecular graphs to {output_path}")


def main() -> None:
    args = parse_args()
    source_dir = args.source_dir.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    reference_path = (
        args.verify_against.expanduser().resolve()
        if args.verify_against is not None
        else None
    )

    if reference_path is None and output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_path}")

    smiles_values = load_unique_smiles(source_dir)
    print(f"Unique molecules across all four CSV files: {len(smiles_values):,}")

    if reference_path is not None:
        verify_graphs(smiles_values, reference_path, not args.no_progress)
        return

    graphs = build_graph_dictionary(smiles_values, not args.no_progress)
    save_exclusively(graphs, output_path)


if __name__ == "__main__":
    main()
