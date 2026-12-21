"""Read ProteinGym files and enforce single-substitution sequence consistency.

This module uses only the standard library so inspection works before installing
the model stack. Positions in processed ProteinGym annotations are one-based.
"""

import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from .studies import DEFAULT_STUDY

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
ASSAY_ID = DEFAULT_STUDY.assay_id
MUTATION = re.compile(r"([ACDEFGHIKLMNPQRSTVWY])([1-9][0-9]*)([ACDEFGHIKLMNPQRSTVWY])")
WINDOW_POLICIES = ("forbid", "centered_1022")
MAX_CENTERED_WINDOW = 1022


@dataclass(frozen=True)
class SequenceWindow:
    policy: str
    full_length: int
    start: int  # 1-based inclusive
    end: int    # 1-based inclusive
    sequence: str

    @property
    def length(self) -> int:
        return self.end - self.start + 1

    @property
    def is_windowed(self) -> bool:
        return self.start != 1 or self.end != self.full_length

    def to_local_position(self, position: int) -> int:
        if not self.start <= position <= self.end:
            raise ValueError(
                f"Position {position} lies outside sequence window [{self.start}, {self.end}]"
            )
        return position - self.start + 1

    def to_dict(self) -> dict:
        return {
            "policy": self.policy,
            "windowed": self.is_windowed,
            "start": self.start,
            "end": self.end,
            "length": self.length,
            "full_length": self.full_length,
        }


def resolve_sequence_window(
    sequence: str,
    positions,
    max_residues: int,
    policy: str = "forbid",
) -> SequenceWindow:
    """Resolve full sequence or an explicit centered window covering all observed positions.

    Positions are 1-based inclusive. Default policy 'forbid' never truncates or windows.
    """
    if policy not in WINDOW_POLICIES:
        raise ValueError(f"Unsupported window policy {policy!r}; expected one of {WINDOW_POLICIES}")
    if max_residues < 1:
        raise ValueError("max_residues must be positive")
    full_length = len(sequence)
    if full_length < 1:
        raise ValueError("Reference sequence cannot be empty")
    pos_list = [int(p) for p in positions]
    if not pos_list:
        raise ValueError("Require at least one observed position")
    min_pos, max_pos = min(pos_list), max(pos_list)
    if min_pos < 1 or max_pos > full_length:
        raise ValueError(f"Observed positions {min_pos}..{max_pos} outside reference 1..{full_length}")

    effective_limit = min(max_residues, MAX_CENTERED_WINDOW) if policy == "centered_1022" else max_residues
    if full_length <= effective_limit:
        return SequenceWindow(policy=policy, full_length=full_length, start=1, end=full_length, sequence=sequence)

    if policy == "forbid":
        raise ValueError(
            f"Reference length {full_length} exceeds model context limit ({max_residues} residues); "
            "truncation is forbidden (use --window-policy centered_1022 if all mutated sites fit in one window)"
        )

    window_len = effective_limit
    span = max_pos - min_pos + 1
    if span > window_len:
        raise ValueError(
            f"Observed mutated span {min_pos}..{max_pos} ({span} residues) exceeds centered window length {window_len}"
        )
    midpoint = (min_pos + max_pos) / 2.0
    start = int(round(midpoint - window_len / 2.0))
    start = max(1, min(full_length - window_len + 1, start))
    end = start + window_len - 1
    if min_pos < start:
        start = min_pos
        end = start + window_len - 1
    elif max_pos > end:
        end = max_pos
        start = end - window_len + 1
    if not (1 <= start <= min_pos and max_pos <= end <= full_length and (end - start + 1) == window_len):
        raise ValueError(f"Failed to construct valid centered window for {min_pos}..{max_pos} in length {full_length}")
    return SequenceWindow(
        policy=policy,
        full_length=full_length,
        start=start,
        end=end,
        sequence=sequence[start - 1 : end],
    )


@dataclass(frozen=True)
class Substitution:
    wild_type: str
    position: int
    alternate: str


def parse_mutation(annotation: str, reference: str) -> Substitution:
    """Reject multis, indels, synonymous changes and numbering mismatches."""
    match = MUTATION.fullmatch(annotation)
    if match is None:
        raise ValueError(f"Expected one canonical substitution (e.g. H24A): {annotation!r}")
    wt, position, alt = match.groups()
    position = int(position)
    if position > len(reference):
        raise ValueError(f"{annotation}: position exceeds reference length {len(reference)}")
    if reference[position - 1] != wt:
        raise ValueError(f"{annotation}: reference residue is {reference[position - 1]}, not {wt}")
    if wt == alt:
        raise ValueError(f"{annotation}: not an amino-acid substitution")
    return Substitution(wt, position, alt)


def reconstruct_reference_from_rows(rows: list[dict]) -> str:
    """Reconstruct and validate a single shared WT sequence from single-mutant rows."""
    if not rows:
        raise ValueError("Cannot reconstruct reference from empty rows")
    wt_seq = None
    for line, row in enumerate(rows, start=2):
        annotation = row.get("mutant", "")
        mutated_sequence = row.get("mutated_sequence", "")
        match = MUTATION.fullmatch(annotation)
        if match is None:
            raise ValueError(f"Row {line}: expected canonical single substitution, got {annotation!r}")
        wt, pos_str, alt = match.groups()
        pos = int(pos_str)
        if wt == alt:
            raise ValueError(f"Row {line}: {annotation} is not an amino-acid substitution")
        if pos > len(mutated_sequence):
            raise ValueError(f"Row {line}: {annotation} exceeds mutated_sequence length {len(mutated_sequence)}")
        if mutated_sequence[pos - 1] != alt:
            raise ValueError(
                f"Row {line}: {annotation} has {mutated_sequence[pos - 1]!r} at {pos}, expected {alt!r}"
            )
        reverted = mutated_sequence[:pos - 1] + wt + mutated_sequence[pos:]
        if wt_seq is None:
            wt_seq = reverted
        elif reverted != wt_seq:
            raise ValueError(f"Row {line}: {annotation} reverts to a different reference sequence")
    if set(wt_seq) - set(AMINO_ACIDS):
        raise ValueError(f"Reference contains non-canonical amino acids: {sorted(set(wt_seq) - set(AMINO_ACIDS))}")
    return wt_seq


def derive_reference_metadata(assay_path: Path, assay_id: str) -> dict:
    """Derive ProteinGym-compatible metadata directly from a single-mutant assay CSV."""
    with assay_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        required = {"mutant", "mutated_sequence", "DMS_score"}
        if not required.issubset(columns):
            raise ValueError(f"Missing columns: {sorted(required - set(columns))}")
        rows = list(reader)
    if not rows:
        raise ValueError("Assay is empty")
    target_seq = reconstruct_reference_from_rows(rows)
    count = str(len(rows))
    return {
        "DMS_id": assay_id,
        "DMS_filename": f"{assay_id}.csv",
        "target_seq": target_seq,
        "seq_len": str(len(target_seq)),
        "includes_multiple_mutants": "FALSE",
        "DMS_total_number_mutants": count,
        "DMS_number_single_mutants": count,
        "DMS_number_multiple_mutants": "0",
        "metadata_source": "derived_from_archive",
    }


def read_reference(path: Path, assay_id: str = ASSAY_ID) -> dict:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        matches = [row for row in csv.DictReader(handle) if row.get("DMS_id") == assay_id]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one reference row for {assay_id}; found {len(matches)}")
    metadata = matches[0]
    sequence = metadata.get("target_seq", "")
    if not sequence or set(sequence) - set(AMINO_ACIDS):
        raise ValueError("Reference must contain only the 20 canonical amino acids")
    if int(metadata["seq_len"]) != len(sequence):
        raise ValueError("Reference seq_len disagrees with target_seq")
    if metadata.get("includes_multiple_mutants", "").upper() != "FALSE":
        raise ValueError("This experiment supports single-substitution assays only")
    return metadata


def read_assay(path: Path, metadata: dict) -> tuple[list[dict], list[Substitution], dict]:
    """Validate every row; never silently drop invalid observations."""
    reference = metadata["target_seq"]
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        required = {"mutant", "mutated_sequence", "DMS_score"}
        if not required.issubset(columns):
            raise ValueError(f"Missing columns: {sorted(required - set(columns))}")
        rows = list(reader)
    if not rows:
        raise ValueError("Assay is empty")
    variants, seen = [], set()
    for line, row in enumerate(rows, start=2):
        try:
            variant = parse_mutation(row["mutant"], reference)
            if row["mutant"] in seen:
                raise ValueError(f"Duplicate mutant: {row['mutant']}")
            seen.add(row["mutant"])
            i = variant.position - 1
            expected = reference[:i] + variant.alternate + reference[i + 1:]
            if row["mutated_sequence"] != expected:
                raise ValueError(f"{row['mutant']}: mutated_sequence does not match annotation")
            score = float(row["DMS_score"])
            if not math.isfinite(score):
                raise ValueError("DMS_score is missing or non-finite")
            row["DMS_score"] = score
            variants.append(variant)
        except (ValueError, TypeError) as error:
            raise ValueError(f"{path.name}, CSV line {line}: {error}") from error
    expected_count = int(metadata["DMS_number_single_mutants"])
    if len(rows) != expected_count or len(rows) != int(metadata["DMS_total_number_mutants"]):
        raise ValueError(f"Found {len(rows)} rows; reference expects {expected_count} singles")
    positions = sorted({v.position for v in variants})
    scores = [r["DMS_score"] for r in rows]
    summary = {
        "assay_id": metadata["DMS_id"], "columns": columns,
        "reference_length": len(reference), "n_variants": len(rows),
        "n_positions": len(positions), "positions": positions,
        "position_min": min(positions), "position_max": max(positions),
        "coverage_of_all_reference_substitutions": len(rows) / (19 * len(reference)),
        "coverage_at_observed_positions": len(rows) / (19 * len(positions)),
        "DMS_score_min": min(scores), "DMS_score_max": max(scores),
        "DMS_score_unique": len(set(scores)),
        "validation": "all rows passed; no filtering or numbering offsets applied",
        "examples": [{k: r[k] for k in ("mutant", "DMS_score")} for r in rows[:5]],
    }
    return rows, variants, summary


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_recorded_path(recorded: str, root: Path = Path('.')) -> Path:
    """Locate a historical artifact without changing its recorded provenance."""
    root = Path(root)
    mapping = json.loads((root / 'configs/artifact-paths.json').read_text())
    path = Path(recorded)
    if path.is_absolute():
        try:
            path = path.relative_to(mapping['recorded_root'])
        except ValueError:
            return path
    for old, new in sorted(mapping['paths'].items(), key=lambda item: len(item[0]), reverse=True):
        source = Path(old)
        if path == source or source in path.parents:
            return root / new / path.relative_to(source)
    return root / path


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
