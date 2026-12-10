#!/usr/bin/env python3
"""Preprocess official Hungarian NVI election archives into the project's CSV schema.

Supported source years in this first release: 2022 and 2026.

Outputs (one directory per year):
  candidate_metadata.csv   county_id, oevk_id, candidate_id, candidate_name
  candidate_votes.csv      county_id, oevk_id, candidate_id, votes
  list_metadata.csv        list_code, list_name, short_name
  list_votes.csv           county_id, oevk_id, list_code, votes
  minority_result.csv      minority_code, minority_name, votes
  postal_votes.csv         list_code, votes

The script intentionally does not assign candidate party affiliations. That is the
separate candidate-metadata augmentation stage described in the project requirements.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

from openpyxl import load_workbook


CSV_SCHEMAS = {
    "candidate_metadata.csv": ["county_id", "oevk_id", "candidate_id", "candidate_name"],
    "candidate_votes.csv": ["county_id", "oevk_id", "candidate_id", "votes"],
    "list_metadata.csv": ["list_code", "list_name", "short_name"],
    "list_votes.csv": ["county_id", "oevk_id", "list_code", "votes"],
    "minority_result.csv": ["minority_code", "minority_name", "votes"],
    "postal_votes.csv": ["list_code", "votes"],
}

# Official Hungarian national-minority names -> stable, readable project codes.
MINORITY_ALIASES = {
    "magyarorszagi nemetek orszagos onkormanyzata": ("nemet", "Magyarországi Németek Országos Önkormányzata"),
    "nemet": ("nemet", "Német"),
    "roma": ("roma", "Roma"),
    "magyarorszagi romanok orszagos onkormanyzata": ("roman", "Magyarországi Románok Országos Önkormányzata"),
    "roman": ("roman", "Román"),
    "ukran orszagos onkormanyzat": ("ukran", "Ukrán Országos Önkormányzat"),
    "ukran": ("ukran", "Ukrán"),
    "magyarorszagi gorogok orszagos onkormanyzata": ("gorog", "Magyarországi Görögök Országos Önkormányzata"),
    "gorog": ("gorog", "Görög"),
    "orszagos szloven onkormanyzat": ("szloven", "Országos Szlovén Önkormányzat"),
    "szloven": ("szloven", "Szlovén"),
    "orszagos horvat onkormanyzat": ("horvat", "Országos Horvát Önkormányzat"),
    "horvat": ("horvat", "Horvát"),
    "bolgar orszagos onkormanyzat": ("bolgar", "Bolgár Országos Önkormányzat"),
    "bolgar": ("bolgar", "Bolgár"),
    "szerb orszagos onkormanyzat": ("szerb", "Szerb Országos Önkormányzat"),
    "szerb": ("szerb", "Szerb"),
    "orszagos ruszin onkormanyzat": ("ruszin", "Országos Ruszin Önkormányzat"),
    "ruszin": ("ruszin", "Ruszin"),
    "orszagos ormeny onkormanyzat": ("ormeny", "Országos Örmény Önkormányzat"),
    "ormeny": ("ormeny", "Örmény"),
    "orszagos szlovak onkormanyzat": ("szlovak", "Országos Szlovák Önkormányzat"),
    "szlovak": ("szlovak", "Szlovák"),
    "orszagos lengyel onkormanyzat": ("lengyel", "Országos Lengyel Önkormányzat"),
    "lengyel": ("lengyel", "Lengyel"),
}

LIST_SHORT_NAMES_2022 = {
    "fidesz": "FIDESZ-KDNP",
    "ellenzek": "Egységben Magyarországért",
    "mi hazank": "Mi Hazánk",
    "normalis elet partja": "NÉP",
    "megoldas mozgalom": "MEMO",
    "magyar ketfarku kutya part": "MKKP",
}


def norm_text(value: Any) -> str:
    if value is None:
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.replace("\u00a0", " ").replace("\n", " ").replace("\r", " ")
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value).replace("\u00a0", " ").replace("\n", " ").replace("\r", " ")).strip()


def code(value: Any, width: int = 2) -> str:
    if value is None or clean_text(value) == "":
        return ""
    if isinstance(value, bool):
        return str(int(value)).zfill(width)
    if isinstance(value, (int, float)):
        if math.isfinite(float(value)) and float(value).is_integer():
            return str(int(value)).zfill(width)
    raw = clean_text(value)
    if re.fullmatch(r"\d+\.0+", raw):
        raw = raw.split(".", 1)[0]
    if raw.isdigit():
        return raw.zfill(width)
    return raw


def integer(value: Any, label: str, blank_zero: bool = True) -> int:
    if value is None or clean_text(value) == "":
        if blank_zero:
            return 0
        raise ValueError(f"{label} is blank")
    if isinstance(value, bool):
        return int(value)
    try:
        number = float(str(value).replace(",", "").strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} is not numeric: {value!r}") from exc
    if not math.isfinite(number) or not number.is_integer():
        raise ValueError(f"{label} must be a whole number: {value!r}")
    return int(number)


def slug(text: str) -> str:
    base = norm_text(text)
    base = re.sub(r"[^a-z0-9]+", "_", base).strip("_")
    return base or "unknown"


def canonical_minority_code(name: str) -> str:
    alias = MINORITY_ALIASES.get(norm_text(name))
    return alias[0] if alias else slug(name)


@dataclass
class WorkbookHandle:
    kind: str
    book: Any
    tempdir: tempfile.TemporaryDirectory | None = None

    def sheet_names(self) -> list[str]:
        if self.kind == "openpyxl":
            return list(self.book.sheetnames)
        return list(self.book.sheet_names())

    def rows(self, sheet_name: str, min_row: int = 1) -> Iterator[tuple[Any, ...]]:
        if self.kind == "openpyxl":
            ws = self.book[sheet_name]
            for row in ws.iter_rows(min_row=min_row, values_only=True):
                yield tuple(row)
        else:
            ws = self.book.sheet_by_name(sheet_name)
            for idx in range(min_row - 1, ws.nrows):
                yield tuple(ws.row_values(idx))

    def close(self) -> None:
        try:
            if self.kind == "openpyxl":
                self.book.close()
            elif hasattr(self.book, "release_resources"):
                self.book.release_resources()
        finally:
            if self.tempdir is not None:
                self.tempdir.cleanup()


def open_workbook_bytes(filename: str, payload: bytes) -> WorkbookHandle:
    ext = Path(filename).suffix.lower()
    if ext == ".xlsx":
        return WorkbookHandle("openpyxl", load_workbook(io.BytesIO(payload), read_only=True, data_only=True))
    if ext != ".xls":
        raise ValueError(f"Unsupported workbook extension for {filename!r}")
    try:
        import xlrd  # type: ignore
        book = xlrd.open_workbook(file_contents=payload, on_demand=True)
        return WorkbookHandle("xlrd", book)
    except ImportError:
        # Portable fallback for environments where xlrd is not installed but
        # LibreOffice is available. The project requirements install xlrd, so
        # this fallback is mainly useful for constrained environments.
        soffice = shutil.which("libreoffice") or shutil.which("soffice")
        if not soffice:
            raise RuntimeError(
                "Reading legacy .xls sources requires xlrd. Install dependencies with "
                "'python -m pip install -r requirements.txt', or install LibreOffice."
            )
        tempdir = tempfile.TemporaryDirectory(prefix="nvi_xls_")
        temp_path = Path(tempdir.name) / "source.xls"
        temp_path.write_bytes(payload)
        proc = subprocess.run(
            [soffice, "--headless", "--convert-to", "xlsx", "--outdir", tempdir.name, str(temp_path)],
            capture_output=True, text=True, timeout=120,
        )
        converted = Path(tempdir.name) / "source.xlsx"
        if proc.returncode != 0 or not converted.exists():
            tempdir.cleanup()
            raise RuntimeError(f"LibreOffice could not convert {filename}: {proc.stderr or proc.stdout}")
        wb = load_workbook(converted, read_only=True, data_only=True)
        return WorkbookHandle("openpyxl", wb, tempdir)


def open_workbook_path(path: Path) -> WorkbookHandle:
    return open_workbook_bytes(path.name, path.read_bytes())


def member_by_keywords(names: list[str], *keywords: str, suffix: str | None = None) -> str:
    candidates = []
    for name in names:
        n = norm_text(Path(name).name)
        if suffix and Path(name).suffix.lower() != suffix.lower():
            continue
        if all(norm_text(k) in n for k in keywords):
            candidates.append(name)
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected one archive member matching keywords {keywords}, found {len(candidates)}: {candidates[:8]}"
        )
    return candidates[0]


def find_input_file(directory: Path, *keywords: str, suffix: str | None = None) -> Path:
    if not directory.exists():
        raise FileNotFoundError(f"Input directory does not exist: {directory}")
    candidates = []
    for path in directory.iterdir():
        if not path.is_file():
            continue
        if suffix and path.suffix.lower() != suffix.lower():
            continue
        normalized = norm_text(path.name)
        if all(norm_text(k) in normalized for k in keywords):
            candidates.append(path)
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected one file in {directory} matching {keywords}, found {len(candidates)}: "
            f"{[p.name for p in candidates]}"
        )
    return candidates[0]


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def validate_unique(rows: list[dict[str, Any]], keys: list[str], label: str) -> None:
    seen = set()
    duplicates = []
    for row in rows:
        key = tuple(row[k] for k in keys)
        if key in seen:
            duplicates.append(key)
        seen.add(key)
    if duplicates:
        raise ValueError(f"{label} contains duplicate keys {keys}: {duplicates[:8]}")


def write_year_outputs(year: int, output_dir: Path, datasets: dict[str, list[dict[str, Any]]], report: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, fields in CSV_SCHEMAS.items():
        rows = datasets.get(filename)
        if rows is None:
            raise ValueError(f"Preprocessor did not produce required dataset {filename}")
        write_csv(output_dir / filename, rows, fields)
    (output_dir / "processing_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def process_2026(raw_dir: Path, output_root: Path) -> dict[str, Any]:
    candidate_zip_path = find_input_file(raw_dir, "oevk", "egyeni", suffix=".zip")
    list_zip_path = find_input_file(raw_dir, "listas", suffix=".zip")
    postal_path = find_input_file(raw_dir, "levelben")
    if postal_path.suffix.lower() not in {".xls", ".xlsx"}:
        raise ValueError(f"Unsupported 2026 postal workbook format: {postal_path.name}")

    candidate_meta: dict[tuple[str, str, str], str] = {}
    candidate_votes: defaultdict[tuple[str, str, str], int] = defaultdict(int)
    station_to_constituency: dict[str, tuple[str, str]] = {}
    candidate_sources: list[str] = []
    candidate_constituencies: set[tuple[str, str]] = set()

    with zipfile.ZipFile(candidate_zip_path) as archive:
        member_names = [n for n in archive.namelist() if Path(n).suffix.lower() in {".xls", ".xlsx"}]
        if not member_names:
            raise ValueError(f"No .xls workbooks found in {candidate_zip_path.name}")
        for member in sorted(member_names):
            payload = archive.read(member)
            book = open_workbook_bytes(member, payload)
            try:
                if "Paraméterek" not in book.sheet_names():
                    raise ValueError(f"{member} has no 'Paraméterek' sheet")
                param_rows = list(book.rows("Paraméterek"))
                county_name = ""
                for row in param_rows:
                    if len(row) > 2 and norm_text(row[1]) == "varmegye neve:":
                        county_name = clean_text(row[2])
                        break
                header_idx = None
                for idx, row in enumerate(param_rows):
                    if len(row) >= 4 and norm_text(row[2]) in {"ssz.", "ssz"} and norm_text(row[3]) in {"jelolt neve", "jelolt neve."}:
                        header_idx = idx
                        break
                if header_idx is None:
                    raise ValueError(f"Could not locate candidate serial/name table in {member} Paraméterek")

                local_meta: dict[tuple[str, str], str] = {}
                for row in param_rows[header_idx + 1:]:
                    if len(row) < 4 or row[1] in (None, "") or row[2] in (None, "") or row[3] in (None, ""):
                        continue
                    oevk_id = code(row[1])
                    candidate_id = code(row[2])
                    candidate_name = clean_text(row[3])
                    if not candidate_name or not oevk_id or not candidate_id:
                        continue
                    local_meta[(oevk_id, candidate_id)] = candidate_name

                county_ids_in_file: set[str] = set()
                for sheet_name in book.sheet_names():
                    match = re.match(r"\s*(\d{1,2})\s*\.\s*evk", norm_text(sheet_name))
                    if not match:
                        continue
                    oevk_id = code(match.group(1))
                    rows_iter = book.rows(sheet_name)
                    try:
                        next(rows_iter)  # title row
                        header = next(rows_iter)
                    except StopIteration:
                        continue
                    candidate_columns: dict[str, int] = {}
                    for col_idx, raw_header in enumerate(header):
                        if col_idx >= 14 and clean_text(raw_header).isdigit():
                            candidate_columns[code(raw_header)] = col_idx
                    missing_candidate_columns = set(
                        cid for (district, cid) in local_meta if district == oevk_id
                    ) - set(candidate_columns)
                    if missing_candidate_columns:
                        raise ValueError(
                            f"Candidate vote columns missing in {member}/{sheet_name}: {sorted(missing_candidate_columns)}"
                        )
                    for row in rows_iter:
                        station_id = clean_text(row[1] if len(row) > 1 else "")
                        if not re.fullmatch(r"\d{2}-\d{3}-\d{3}-\d", station_id):
                            continue
                        county_id = station_id[:2]
                        county_ids_in_file.add(county_id)
                        prior = station_to_constituency.get(station_id)
                        current = (county_id, oevk_id)
                        if prior is not None and prior != current:
                            raise ValueError(f"Polling station {station_id} appears in two constituencies: {prior}, {current}")
                        station_to_constituency[station_id] = current
                        candidate_constituencies.add(current)
                        for candidate_id, col_idx in candidate_columns.items():
                            value = row[col_idx] if col_idx < len(row) else None
                            candidate_votes[(county_id, oevk_id, candidate_id)] += integer(
                                value, f"{member}/{sheet_name}/{station_id}/candidate {candidate_id}"
                            )

                if len(county_ids_in_file) != 1:
                    raise ValueError(f"Expected exactly one county ID in {member}, found {sorted(county_ids_in_file)}")
                county_id = next(iter(county_ids_in_file))
                for (oevk_id, candidate_id), candidate_name in local_meta.items():
                    key = (county_id, oevk_id, candidate_id)
                    if key in candidate_meta:
                        raise ValueError(f"Duplicate candidate metadata key in 2026 source: {key}")
                    candidate_meta[key] = candidate_name
                candidate_sources.append(member)
            finally:
                book.close()

    metadata_keys = set(candidate_meta)
    vote_keys = set(candidate_votes)
    if metadata_keys != vote_keys:
        raise ValueError(
            "2026 candidate metadata/vote coverage mismatch. "
            f"Metadata without votes: {sorted(metadata_keys - vote_keys)[:8]}; "
            f"votes without metadata: {sorted(vote_keys - metadata_keys)[:8]}"
        )

    # Build station -> constituency mapping first, then aggregate party-list results.
    list_meta_by_code: dict[str, dict[str, str]] = {}
    list_votes: defaultdict[tuple[str, str, str], int] = defaultdict(int)
    minority_votes: defaultdict[str, int] = defaultdict(int)
    minority_display: dict[str, str] = {}
    aggregate_minorities_by_county: defaultdict[str, int] = defaultdict(int)
    individual_minorities_by_county: defaultdict[str, int] = defaultdict(int)
    party_meta_sources: list[str] = []
    list_stations: set[str] = set()

    with zipfile.ZipFile(list_zip_path) as archive:
        member_names = [n for n in archive.namelist() if Path(n).suffix.lower() in {".xls", ".xlsx"}]
        if not member_names:
            raise ValueError(f"No .xls workbooks found in {list_zip_path.name}")
        for member in sorted(member_names):
            book = open_workbook_bytes(member, archive.read(member))
            try:
                if "Paraméterek" not in book.sheet_names():
                    raise ValueError(f"{member} has no 'Paraméterek' sheet")
                param_rows = list(book.rows("Paraméterek"))
                list_header_idx = None
                for idx, row in enumerate(param_rows):
                    if len(row) >= 3 and norm_text(row[0]) == "sorszam" and norm_text(row[1]) == "rovid nev" and norm_text(row[2]) == "teljes nev":
                        list_header_idx = idx
                        break
                if list_header_idx is None:
                    raise ValueError(f"Could not locate party-list table in {member} Paraméterek")
                for row in param_rows[list_header_idx + 1:]:
                    if len(row) < 3 or row[0] in (None, "") or row[2] in (None, ""):
                        continue
                    list_code = code(row[0])
                    candidate_record = {
                        "list_code": list_code,
                        "list_name": clean_text(row[2]),
                        "short_name": clean_text(row[1]),
                    }
                    if list_code in list_meta_by_code and list_meta_by_code[list_code] != candidate_record:
                        raise ValueError(f"List metadata differs across 2026 county files for list code {list_code}")
                    list_meta_by_code[list_code] = candidate_record

                found_party_sheet = False
                for sheet_name in book.sheet_names():
                    if norm_text(sheet_name) == "parameterok":
                        continue
                    rows_iter = book.rows(sheet_name)
                    try:
                        next(rows_iter)  # title row
                        header = next(rows_iter)
                    except StopIteration:
                        continue
                    if len(header) < 3 or norm_text(header[1]) != "szavazokor azonosito":
                        continue
                    columns = {
                        code(raw_header): col_idx
                        for col_idx, raw_header in enumerate(header)
                        if col_idx >= 2 and clean_text(raw_header).isdigit()
                    }
                    if len(columns) == len(list_meta_by_code) and columns:
                        found_party_sheet = True
                        for row in rows_iter:
                            station_id = clean_text(row[1] if len(row) > 1 else "")
                            if not re.fullmatch(r"\d{2}-\d{3}-\d{3}-\d", station_id):
                                continue
                            if station_id not in station_to_constituency:
                                raise ValueError(f"2026 list workbook contains station not found in OEVK workbooks: {station_id}")
                            county_id, oevk_id = station_to_constituency[station_id]
                            list_stations.add(station_id)
                            for list_code, col_idx in columns.items():
                                value = row[col_idx] if col_idx < len(row) else None
                                list_votes[(county_id, oevk_id, list_code)] += integer(
                                    value, f"{member}/{sheet_name}/{station_id}/list {list_code}"
                                )
                        break
                if not found_party_sheet:
                    raise ValueError(f"Could not locate 2026 party-list vote sheet in {member}")

                # National-minority vote sheets: each minority block is seven columns
                # wide (A,F,O,K,L,M,N); N is the valid-vote total.
                found_minority_sheet = False
                for sheet_name in book.sheet_names():
                    rows_iter = book.rows(sheet_name)
                    try:
                        group_header = next(rows_iter)
                        subheader = next(rows_iter)
                    except StopIteration:
                        continue
                    if len(subheader) < 30 or norm_text(subheader[1]) != "szavazokor azonosito":
                        continue
                    group_starts: list[tuple[int, str, int]] = []
                    aggregate_col: int | None = None
                    for col_idx, heading in enumerate(group_header):
                        if col_idx < 2 or not clean_text(heading):
                            continue
                        label = clean_text(heading)
                        label_norm = norm_text(label)
                        try:
                            n_offset = [norm_text(x) for x in subheader[col_idx:col_idx + 7]].index("n")
                        except ValueError:
                            continue
                        n_col = col_idx + n_offset
                        if label_norm == "nemzetisegi osszesen":
                            aggregate_col = n_col
                        elif label_norm != "partlistas":
                            group_starts.append((col_idx, label, n_col))
                    if not group_starts:
                        continue
                    found_minority_sheet = True
                    for row in rows_iter:
                        station_id = clean_text(row[1] if len(row) > 1 else "")
                        if not re.fullmatch(r"\d{2}-\d{3}-\d{3}-\d", station_id):
                            continue
                        county_id = station_id[:2]
                        row_minor_total = 0
                        for _start, label, n_col in group_starts:
                            value = row[n_col] if n_col < len(row) else None
                            votes = integer(value, f"{member}/{sheet_name}/{station_id}/{label}")
                            key = canonical_minority_code(label)
                            minority_votes[key] += votes
                            minority_display[key] = label
                            row_minor_total += votes
                        individual_minorities_by_county[county_id] += row_minor_total
                        if aggregate_col is not None:
                            reported_total = integer(row[aggregate_col] if aggregate_col < len(row) else None,
                                                     f"{member}/{sheet_name}/{station_id}/minority aggregate")
                            aggregate_minorities_by_county[county_id] += reported_total
                    break
                if not found_minority_sheet:
                    raise ValueError(f"Could not locate 2026 national-minority vote sheet in {member}")
                party_meta_sources.append(member)
            finally:
                book.close()

    minority_aggregate_mismatches = {
        county: (aggregate_minorities_by_county.get(county, 0), individual_minorities_by_county.get(county, 0))
        for county in set(aggregate_minorities_by_county) | set(individual_minorities_by_county)
        if aggregate_minorities_by_county.get(county, 0) != individual_minorities_by_county.get(county, 0)
    }
    if minority_aggregate_mismatches:
        raise ValueError(
            "2026 individual minority totals do not reconcile to the NVI "
            f"'Nemzetiségi összesen' block: {minority_aggregate_mismatches}"
        )

    if set(list_meta_by_code) != {code(i) for i in range(1, 6)}:
        raise ValueError(f"Expected 2026 list codes 01..05, found {sorted(list_meta_by_code)}")
    if list_stations != set(station_to_constituency):
        raise ValueError(
            "2026 polling-station coverage differs between list and constituency workbooks. "
            f"Missing list stations: {sorted(set(station_to_constituency)-list_stations)[:8]}; "
            f"extra list stations: {sorted(list_stations-set(station_to_constituency))[:8]}"
        )

    # Postal .xls: locate the row whose headings contain all five list serials;
    # the immediately following row carries the valid postal votes.
    postal_book = open_workbook_path(postal_path)
    try:
        postal_matches: list[dict[str, int]] = []
        for sheet_name in postal_book.sheet_names():
            rows = list(postal_book.rows(sheet_name))
            for idx, row in enumerate(rows[:-1]):
                columns = {code(v): j for j, v in enumerate(row) if clean_text(v).isdigit() and code(v) in list_meta_by_code}
                if set(columns) == set(list_meta_by_code):
                    values = rows[idx + 1]
                    totals = {list_code: integer(values[col], f"{postal_path.name}/{sheet_name}/list {list_code}")
                              for list_code, col in columns.items()}
                    postal_matches.append(totals)
        unique_matches = {tuple(sorted(item.items())) for item in postal_matches}
        if len(unique_matches) != 1:
            raise ValueError(f"Expected one unique 2026 postal vote result row; found {postal_matches}")
        postal_totals = dict(next(iter(unique_matches)))
    finally:
        postal_book.close()

    constituencies = sorted(candidate_constituencies)
    candidate_metadata_rows = [
        {"county_id": county, "oevk_id": oevk, "candidate_id": cid, "candidate_name": name}
        for (county, oevk, cid), name in sorted(candidate_meta.items(), key=lambda x: (x[0][0], x[0][1], int(x[0][2])))
    ]
    candidate_vote_rows = [
        {"county_id": county, "oevk_id": oevk, "candidate_id": cid,
         "votes": candidate_votes.get((county, oevk, cid), 0)}
        for county, oevk, cid in sorted(candidate_meta, key=lambda x: (x[0], x[1], int(x[2])))
    ]
    list_metadata_rows = [list_meta_by_code[k] for k in sorted(list_meta_by_code)]
    list_vote_rows = [
        {"county_id": county, "oevk_id": oevk, "list_code": list_code,
         "votes": list_votes.get((county, oevk, list_code), 0)}
        for county, oevk in constituencies for list_code in sorted(list_meta_by_code)
    ]
    minority_rows = [
        {"minority_code": key, "minority_name": minority_display[key], "votes": votes}
        for key, votes in sorted(minority_votes.items())
    ]
    postal_rows = [{"list_code": key, "votes": postal_totals.get(key, 0)} for key in sorted(list_meta_by_code)]

    validate_unique(candidate_metadata_rows, ["county_id", "oevk_id", "candidate_id"], "2026 candidate_metadata")
    validate_unique(candidate_vote_rows, ["county_id", "oevk_id", "candidate_id"], "2026 candidate_votes")
    validate_unique(list_metadata_rows, ["list_code"], "2026 list_metadata")
    validate_unique(list_vote_rows, ["county_id", "oevk_id", "list_code"], "2026 list_votes")
    validate_unique(minority_rows, ["minority_code"], "2026 minority_result")
    validate_unique(postal_rows, ["list_code"], "2026 postal_votes")

    # Source-data checks for known aggregate totals. These are checks on the supplied
    # workbook contents, not hardcoded vote values used in the transformation.
    domestic_by_code = {c: sum(r["votes"] for r in list_vote_rows if r["list_code"] == c) for c in list_meta_by_code}
    postal_by_code = postal_totals
    report = {
        "year": 2026,
        "source_files": {
            "candidate_zip": candidate_zip_path.name,
            "list_zip": list_zip_path.name,
            "postal_workbook": postal_path.name,
            "candidate_workbooks_processed": len(candidate_sources),
            "list_workbooks_processed": len(party_meta_sources),
        },
        "record_counts": {
            "constituencies": len(constituencies),
            "polling_stations": len(station_to_constituency),
            "candidate_metadata": len(candidate_metadata_rows),
            "candidate_votes": len(candidate_vote_rows),
            "list_metadata": len(list_metadata_rows),
            "list_votes": len(list_vote_rows),
            "minority_result": len(minority_rows),
            "postal_votes": len(postal_rows),
        },
        "vote_totals": {
            "candidate_votes": sum(r["votes"] for r in candidate_vote_rows),
            "domestic_party_list_votes": sum(domestic_by_code.values()),
            "domestic_party_list_votes_by_code": domestic_by_code,
            "postal_party_list_votes": sum(postal_by_code.values()),
            "postal_party_list_votes_by_code": postal_by_code,
            "national_minority_list_votes": sum(r["votes"] for r in minority_rows),
            "threshold_denominator": sum(domestic_by_code.values()) + sum(postal_by_code.values()) + sum(r["votes"] for r in minority_rows),
            "national_minority_votes_by_code": {r["minority_code"]: r["votes"] for r in minority_rows},
        },
        "checks": {
            "candidate_metadata_vote_keys_match": set(candidate_meta) == set(candidate_votes),
            "list_and_candidate_polling_station_coverage_match": list_stations == set(station_to_constituency),
            "constituencies": len(constituencies),
            "candidate_count": len(candidate_metadata_rows),
            "list_count": len(list_metadata_rows),
            "minority_count": len(minority_rows),
            "minority_detail_totals_match_nvi_aggregate": not minority_aggregate_mismatches,
        },
        "notes": [
            "candidate_id is the candidate serial number (SSZ.) shown in the NVI workbook's Paraméterek sheet, zero-padded for stable CSV keys.",
            "list_code is the NVI list serial number shown in the NVI workbook's Paraméterek sheet.",
            "list_votes are aggregated from polling-station list votes to county_id + oevk_id + list_code using the station-to-OEVK mapping from the candidate workbooks.",
            "minority_result uses the valid-vote column N in each national-minority block; the 'Nemzetiségi összesen' block is not emitted as a separate minority.",
            "Candidate party affiliations are intentionally not included; they belong to the separate augmentation step in the requirements document.",
        ],
    }
    datasets = {
        "candidate_metadata.csv": candidate_metadata_rows,
        "candidate_votes.csv": candidate_vote_rows,
        "list_metadata.csv": list_metadata_rows,
        "list_votes.csv": list_vote_rows,
        "minority_result.csv": minority_rows,
        "postal_votes.csv": postal_rows,
    }
    write_year_outputs(2026, output_root / "2026", datasets, report)
    return report


def process_2022(raw_dir: Path, output_root: Path) -> dict[str, Any]:
    archive_path = find_input_file(raw_dir, suffix=".zip")
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.namelist()
        member_map = {
            "candidate_final": member_by_keywords(members, "egyeni", "erjkv", suffix=".xlsx"),
            "candidate_station": member_by_keywords(members, "egyeni", "szkjkv", suffix=".xlsx"),
            "list_station": member_by_keywords(members, "listas", "szkjkv", suffix=".xlsx"),
            "postal": member_by_keywords(members, "levelben", suffix=".xlsx"),
            "national_list": member_by_keywords(members, "orszagos", "listas", suffix=".xlsx"),
        }
        books: dict[str, WorkbookHandle] = {}
        try:
            for key, member in member_map.items():
                books[key] = open_workbook_bytes(member, archive.read(member))

            # Candidate metadata and official candidate totals from the nationwide
            # OEVK final-results workbook. candidate_id is a local sequential key,
            # because this NVI summary sheet does not publish a candidate serial.
            cand_final_sheet = books["candidate_final"].sheet_names()[0]
            candidate_meta: dict[tuple[str, str, str], str] = {}
            official_candidate_votes: dict[tuple[str, str, str], int] = {}
            org_by_candidate: dict[tuple[str, str, str], str] = {}
            candidate_name_to_id: dict[tuple[str, str, str], str] = {}
            current_constituency: tuple[str, str] | None = None
            sequence: Counter[tuple[str, str]] = Counter()
            for row in books["candidate_final"].rows(cand_final_sheet, min_row=2):
                typ = clean_text(row[0] if len(row) > 0 else "")
                if typ == "F":
                    current_constituency = (code(row[3]), code(row[5]))
                elif typ == "T" and current_constituency and len(row) > 17 and clean_text(row[15]):
                    county_id, oevk_id = current_constituency
                    candidate_name = clean_text(row[15])
                    organization = clean_text(row[16])
                    votes = integer(row[17], f"{member_map['candidate_final']}/{candidate_name}/official total")
                    sequence[current_constituency] += 1
                    candidate_id = code(sequence[current_constituency])
                    key = (county_id, oevk_id, candidate_id)
                    name_key = (county_id, oevk_id, norm_text(candidate_name))
                    if name_key in candidate_name_to_id:
                        raise ValueError(f"Duplicate candidate name within 2022 constituency: {name_key}")
                    candidate_meta[key] = candidate_name
                    candidate_name_to_id[name_key] = candidate_id
                    official_candidate_votes[key] = votes
                    org_by_candidate[key] = organization

            if not candidate_meta:
                raise ValueError("No candidate records extracted from 2022 final OEVK results")

            # Aggregate individual votes from the polling-station protocol. Each F
            # row identifies a station and its constituency; following T rows list
            # candidates and their station-level votes.
            candidate_vote_totals: defaultdict[tuple[str, str, str], int] = defaultdict(int)
            current_constituency = None
            candidate_station_rows = 0
            for row in books["candidate_station"].rows(books["candidate_station"].sheet_names()[0], min_row=2):
                record_id = clean_text(row[0] if row else "")
                if record_id.endswith("F") and len(row) > 5 and row[3] not in (None, "") and row[5] not in (None, ""):
                    current_constituency = (code(row[3]), code(row[5]))
                elif record_id.endswith("T") and current_constituency and len(row) > 19 and clean_text(row[17]):
                    candidate_station_rows += 1
                    county_id, oevk_id = current_constituency
                    candidate_name = clean_text(row[17])
                    name_key = (county_id, oevk_id, norm_text(candidate_name))
                    if name_key not in candidate_name_to_id:
                        raise ValueError(f"2022 station-level candidate not found in final metadata: {current_constituency}, {candidate_name}")
                    candidate_id = candidate_name_to_id[name_key]
                    votes = integer(row[19], f"{member_map['candidate_station']}/{candidate_name}/station votes")
                    candidate_vote_totals[(county_id, oevk_id, candidate_id)] += votes

            if set(candidate_vote_totals) != set(candidate_meta):
                missing = sorted(set(candidate_meta) - set(candidate_vote_totals))
                extra = sorted(set(candidate_vote_totals) - set(candidate_meta))
                raise ValueError(f"2022 candidate vote coverage mismatch. Missing {missing[:8]}; extra {extra[:8]}")
            candidate_total_mismatches = {
                key: (official_candidate_votes[key], candidate_vote_totals[key])
                for key in candidate_meta if official_candidate_votes[key] != candidate_vote_totals[key]
            }
            if candidate_total_mismatches:
                sample = list(candidate_total_mismatches.items())[:8]
                raise ValueError(f"2022 station-level candidate votes do not reconcile to final OEVK totals: {sample}")

            # Party-list metadata is read from the NVI national list result. The
            # source does not expose a list serial in this table; create a stable
            # two-digit code in source-table order and document that convention.
            national_sheet = books["national_list"].sheet_names()[0]
            national_rows = list(books["national_list"].rows(national_sheet))
            list_names: list[str] = []
            official_national_party_votes: dict[str, int] = {}
            for row in national_rows[2:]:
                if len(row) > 15 and clean_text(row[14]):
                    name = clean_text(row[14])
                    if name not in list_names:
                        list_names.append(name)
                        official_national_party_votes[name] = integer(row[15], f"{name}/national list total")
            if not list_names:
                raise ValueError("No 2022 party lists found in NVI national list results")
            list_name_to_code: dict[str, str] = {}
            list_meta_rows: list[dict[str, str]] = []
            for idx, name in enumerate(list_names, start=1):
                key = norm_text(name)
                if "fidesz" in key:
                    short = LIST_SHORT_NAMES_2022["fidesz"]
                elif "demokratikus koalicio" in key and "jobbik" in key:
                    short = LIST_SHORT_NAMES_2022["ellenzek"]
                elif "mi hazank" in key:
                    short = LIST_SHORT_NAMES_2022["mi hazank"]
                elif "normalis elet partja" in key:
                    short = LIST_SHORT_NAMES_2022["normalis elet partja"]
                elif "megoldas mozgalom" in key:
                    short = LIST_SHORT_NAMES_2022["megoldas mozgalom"]
                elif "magyar ketfarku kutya part" in key:
                    short = LIST_SHORT_NAMES_2022["magyar ketfarku kutya part"]
                else:
                    short = f"List {idx:02d}"
                list_code = code(idx)
                list_name_to_code[key] = list_code
                list_meta_rows.append({"list_code": list_code, "list_name": name, "short_name": short})

            # Minority totals are in the national-list result table, separate from
            # the six party lists and separate from postal party-list votes.
            minority_totals: dict[str, tuple[str, int]] = {}
            for row in national_rows[1:]:
                if len(row) > 22 and clean_text(row[20]) and row[21] not in (None, ""):
                    name = clean_text(row[20])
                    votes = integer(row[21], f"{name}/minority national total")
                    if votes or "orszagos" in norm_text(name) or "onkormanyzat" in norm_text(name):
                        minority_totals[name] = (canonical_minority_code(name), votes)
            if not minority_totals:
                raise ValueError("Could not find 2022 minority list totals in national list result sheet")
            minority_rows = [
                {"minority_code": code_slug, "minority_name": name, "votes": votes}
                for name, (code_slug, votes) in sorted(minority_totals.items(), key=lambda item: item[1][0])
            ]
            minority_name_keys = {norm_text(name) for name in minority_totals}
            national_valid_list_votes = integer(national_rows[1][6], "2022 national valid list ballots")

            # Domestic constituency list votes. Minority-list records are excluded
            # here because the requirements define them as minority_result.csv.
            list_vote_totals: defaultdict[tuple[str, str, str], int] = defaultdict(int)
            unknown_nonparty_names: set[str] = set()
            list_station_rows = 0
            current_constituency = None
            for row in books["list_station"].rows(books["list_station"].sheet_names()[0], min_row=2):
                record_id = clean_text(row[0] if row else "")
                if record_id.endswith("F") and len(row) > 5 and row[3] not in (None, "") and row[5] not in (None, ""):
                    current_constituency = (code(row[3]), code(row[5]))
                elif record_id.endswith("T") and current_constituency and len(row) > 19 and clean_text(row[18]):
                    name = clean_text(row[18])
                    name_key = norm_text(name)
                    votes = integer(row[19], f"{member_map['list_station']}/{name}/station list votes")
                    if name_key in list_name_to_code:
                        county_id, oevk_id = current_constituency
                        list_code = list_name_to_code[name_key]
                        list_vote_totals[(county_id, oevk_id, list_code)] += votes
                        list_station_rows += 1
                    elif name_key in minority_name_keys:
                        # Properly separated into minority_result.csv.
                        continue
                    else:
                        unknown_nonparty_names.add(name)
            if unknown_nonparty_names:
                raise ValueError(f"Unrecognized 2022 list names in station-level data: {sorted(unknown_nonparty_names)[:12]}")

            constituencies = sorted({key[:2] for key in candidate_meta})
            expected_list_keys = {(county, oevk, list_code) for county, oevk in constituencies for list_code in list_name_to_code.values()}
            if set(list_vote_totals) != expected_list_keys:
                missing = sorted(expected_list_keys - set(list_vote_totals))
                extra = sorted(set(list_vote_totals) - expected_list_keys)
                raise ValueError(f"2022 list-vote coverage mismatch. Missing {missing[:8]}; extra {extra[:8]}")

            # Postal votes are national by party list. Map official list names to
            # the deterministic local list_code assigned above.
            postal_sheet = books["postal"].sheet_names()[0]
            postal_totals: dict[str, int] = {}
            for row in books["postal"].rows(postal_sheet, min_row=2):
                if len(row) > 10 and clean_text(row[9]):
                    name_key = norm_text(row[9])
                    if name_key not in list_name_to_code:
                        raise ValueError(f"2022 postal workbook has a list not found in list metadata: {clean_text(row[9])}")
                    postal_totals[list_name_to_code[name_key]] = integer(row[10], f"2022 postal votes/{row[9]}")
            if set(postal_totals) != set(list_name_to_code.values()):
                raise ValueError(f"2022 postal workbook does not cover every party list: {sorted(postal_totals)}")

            domestic_by_code = {c: sum(v for (county, oevk, list_code), v in list_vote_totals.items() if list_code == c)
                                for c in list_name_to_code.values()}
            # NVI's nationwide party-list vote totals in the national results sheet
            # include both domestic and postal list votes, but not compensation.
            official_total_by_code = {list_name_to_code[norm_text(name)]: votes
                                      for name, votes in official_national_party_votes.items()}
            combined_by_code = {c: domestic_by_code[c] + postal_totals[c] for c in domestic_by_code}
            list_total_mismatches = {c: (official_total_by_code.get(c), combined_by_code[c])
                                     for c in combined_by_code if official_total_by_code.get(c) != combined_by_code[c]}
            if list_total_mismatches:
                raise ValueError(f"2022 domestic + postal list votes do not reconcile to NVI national totals: {list_total_mismatches}")
            threshold_denominator = sum(combined_by_code.values()) + sum(r["votes"] for r in minority_rows)
            if threshold_denominator != national_valid_list_votes:
                raise ValueError(
                    "2022 party-list votes (domestic + postal) plus minority-list votes "
                    f"({threshold_denominator}) do not reconcile to the NVI valid-list total ({national_valid_list_votes})"
                )

            candidate_metadata_rows = [
                {"county_id": county, "oevk_id": oevk, "candidate_id": cid, "candidate_name": name}
                for (county, oevk, cid), name in sorted(candidate_meta.items(), key=lambda x: (x[0][0], x[0][1], int(x[0][2])))
            ]
            candidate_vote_rows = [
                {"county_id": county, "oevk_id": oevk, "candidate_id": cid,
                 "votes": candidate_vote_totals[(county, oevk, cid)]}
                for county, oevk, cid in sorted(candidate_meta, key=lambda x: (x[0], x[1], int(x[2])))
            ]
            list_vote_rows = [
                {"county_id": county, "oevk_id": oevk, "list_code": list_code,
                 "votes": list_vote_totals.get((county, oevk, list_code), 0)}
                for county, oevk in constituencies for list_code in sorted(list_name_to_code.values())
            ]
            postal_rows = [{"list_code": c, "votes": postal_totals[c]} for c in sorted(postal_totals)]

            validate_unique(candidate_metadata_rows, ["county_id", "oevk_id", "candidate_id"], "2022 candidate_metadata")
            validate_unique(candidate_vote_rows, ["county_id", "oevk_id", "candidate_id"], "2022 candidate_votes")
            validate_unique(list_meta_rows, ["list_code"], "2022 list_metadata")
            validate_unique(list_vote_rows, ["county_id", "oevk_id", "list_code"], "2022 list_votes")
            validate_unique(minority_rows, ["minority_code"], "2022 minority_result")
            validate_unique(postal_rows, ["list_code"], "2022 postal_votes")

            report = {
                "year": 2022,
                "source_archive": archive_path.name,
                "source_members": member_map,
                "record_counts": {
                    "constituencies": len(constituencies),
                    "candidate_metadata": len(candidate_metadata_rows),
                    "candidate_votes": len(candidate_vote_rows),
                    "candidate_station_candidate_rows": candidate_station_rows,
                    "list_metadata": len(list_meta_rows),
                    "list_votes": len(list_vote_rows),
                    "list_station_party_vote_rows": list_station_rows,
                    "minority_result": len(minority_rows),
                    "postal_votes": len(postal_rows),
                },
                "vote_totals": {
                    "candidate_votes": sum(r["votes"] for r in candidate_vote_rows),
                    "domestic_party_list_votes": sum(domestic_by_code.values()),
                    "domestic_party_list_votes_by_code": domestic_by_code,
                    "postal_party_list_votes": sum(postal_totals.values()),
                    "postal_party_list_votes_by_code": postal_totals,
                    "party_list_votes_domestic_plus_postal_by_code": combined_by_code,
                    "national_minority_list_votes": sum(r["votes"] for r in minority_rows),
                    "threshold_denominator": threshold_denominator,
                    "national_valid_list_votes_nvi": national_valid_list_votes,
                    "national_minority_votes_by_code": {r["minority_code"]: r["votes"] for r in minority_rows},
                },
                "checks": {
                    "candidate_votes_match_final_oevk_results": not candidate_total_mismatches,
                    "domestic_plus_postal_list_votes_match_nvi_national_totals": not list_total_mismatches,
                    "candidate_metadata_vote_keys_match": set(candidate_meta) == set(candidate_vote_totals),
                    "constituencies": len(constituencies),
                },
                "notes": [
                    "candidate_id is a deterministic two-digit sequence in the order candidates appear in the official NVI OEVK final-results table; the source archive does not provide a candidate serial in this table.",
                    "list_code is a deterministic two-digit sequence in the order party lists appear in the official NVI national list results table; it is a project join key, not an asserted NVI ballot serial.",
                    "short_name is a concise display alias derived from the official full list name because this 2022 source table does not provide a separate short-name field.",
                    "Minority-list station votes are excluded from list_votes.csv and represented in minority_result.csv, as defined in the project requirements.",
                    "Candidate affiliations are intentionally not included in candidate_metadata.csv; they belong to the separate augmentation stage.",
                ],
            }
            datasets = {
                "candidate_metadata.csv": candidate_metadata_rows,
                "candidate_votes.csv": candidate_vote_rows,
                "list_metadata.csv": list_meta_rows,
                "list_votes.csv": list_vote_rows,
                "minority_result.csv": minority_rows,
                "postal_votes.csv": postal_rows,
            }
            write_year_outputs(2022, output_root / "2022", datasets, report)
            return report
        finally:
            for book in books.values():
                book.close()


def print_summary(report: dict[str, Any]) -> None:
    year = report["year"]
    counts = report["record_counts"]
    totals = report["vote_totals"]
    print(f"\n{year} preprocessing complete")
    print("-" * 34)
    print(f"Constituencies:       {counts['constituencies']}")
    print(f"Candidates:           {counts['candidate_metadata']}")
    print(f"Candidate votes:      {totals['candidate_votes']:,}")
    print(f"Party lists:          {counts['list_metadata']}")
    print(f"List vote rows:       {counts['list_votes']}")
    print(f"Domestic list votes:  {totals['domestic_party_list_votes']:,}")
    print(f"Postal list votes:    {totals['postal_party_list_votes']:,}")
    print(f"Minority lists:       {counts['minority_result']}")
    print(f"Minority votes:       {totals['national_minority_list_votes']:,}")
    print(f"Output:               data/processed/{year}/")
    for key, value in report.get("checks", {}).items():
        print(f"Check {key}: {value}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Preprocess official NVI election result archives into standardized CSV files.")
    parser.add_argument("--year", choices=["2022", "2026", "all"], default="all",
                        help="Election year to preprocess (default: all available years).")
    parser.add_argument("--raw-root", type=Path, default=Path(__file__).resolve().parent / "election_data" / "raw",
                        help="Directory containing one subdirectory per election year.")
    parser.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parent / "election_data" / "processed",
                        help="Directory in which year-specific CSV folders are written.")
    args = parser.parse_args()
    raw_root = args.raw_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    years = [2022, 2026] if args.year == "all" else [int(args.year)]
    try:
        for year in years:
            report = process_2022(raw_root / "2022", output_root) if year == 2022 else process_2026(raw_root / "2026", output_root)
            print_summary(report)
    except Exception as exc:
        print(f"PREPROCESSING ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
