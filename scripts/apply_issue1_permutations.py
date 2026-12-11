"""Idempotently materialize Issue #1 triple identity permutations across cases, overrides, and voice bindings."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT_DEFAULT = Path(__file__).resolve().parents[1]
BASELINE_DEFAULT = Path(os.environ.get("MUBENCH_BASELINE_REPO", "."))
OVERRIDES_REL = Path(
    "runtime/core/src/experiments/tau_multiuser_voice/reviewed_event_overrides_v08.json"
)
BINDINGS_REL = Path("assets/voices/bindings.json")


def _atomic_write_text(path: Path, content: str, dry_run: bool = False) -> bool:
    if path.exists() and path.read_text(encoding="utf-8") == content:
        return False
    if dry_run:
        return True
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)
    return True


def _dump_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=ROOT_DEFAULT)
    parser.add_argument(
        "--baseline-repo",
        type=Path,
        default=BASELINE_DEFAULT if BASELINE_DEFAULT.exists() else None,
        help="Optional read-only baseline repo for clean idempotent re-materialization.",
    )
    parser.add_argument(
        "--no-baseline",
        action="store_true",
        help="Do not read from baseline repo; operate strictly in-place on --repo-root.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    baseline_repo = None if args.no_baseline else (
        args.baseline_repo.resolve() if args.baseline_repo else None
    )
    if baseline_repo is not None and baseline_repo == repo_root:
        raise ValueError("--baseline-repo must not equal --repo-root")

    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from mubench.config import activate, profile

    activate(profile("native", "tool_free"))

    from experiments.tau_multiuser_voice.event_review_v11 import CaseEventReview
    from experiments.tau_multiuser_voice.models import MultiUserVoiceCase
    from experiments.tau_multiuser_voice.permutation import (
        PERMUTATION_VERSION,
        permute_case_dict,
        permute_override_entry,
    )
    from experiments.tau_multiuser_voice.voice_catalog import GlobalVoiceBindingManifest

    cases_written = 0
    subset_counts: dict[str, int] = {}
    permuted_cases_by_id: dict[str, dict[str, Any]] = {}
    source_cases_by_id: dict[str, dict[str, Any]] = {}

    for subset in ("tool_free", "tool_augmented"):
        target_dir = repo_root / "cases" / subset
        source_dir = (baseline_repo / "cases" / subset) if baseline_repo else target_dir
        paths = sorted(source_dir.glob("*.json"))
        subset_counts[subset] = len(paths)
        for src_path in paths:
            src_dict = json.loads(src_path.read_text(encoding="utf-8"))
            permuted = permute_case_dict(src_dict)
            validated = MultiUserVoiceCase.model_validate(permuted)
            perm_meta = validated.task_contract_revision.get("identity_permutation", {})
            if perm_meta.get("version") != PERMUTATION_VERSION:
                raise RuntimeError(f"Missing permutation metadata in {src_path.name}")
            case_id = validated.case_id
            source_cases_by_id[case_id] = src_dict
            permuted_cases_by_id[case_id] = permuted
            dst_path = target_dir / src_path.name
            if _atomic_write_text(dst_path, _dump_json(permuted), dry_run=args.dry_run):
                cases_written += 1

    # Update reviewed_event_overrides_v08.json idempotently
    target_ov_path = repo_root / OVERRIDES_REL
    src_ov_path = (
        (baseline_repo / OVERRIDES_REL)
        if baseline_repo and (baseline_repo / OVERRIDES_REL).exists()
        else target_ov_path
    )
    ov_data = json.loads(src_ov_path.read_text(encoding="utf-8"))
    already_permuted_ov = (
        src_ov_path == target_ov_path
        and ov_data.get("identity_permutation_version") == PERMUTATION_VERSION
    )
    if already_permuted_ov:
        for case_id, entry in ov_data["cases"].items():
            CaseEventReview.model_validate(entry)
        overrides_written = False
        overrides_updated = 0
    else:
        new_cases: dict[str, Any] = {}
        overrides_updated = 0
        for case_id, entry in ov_data["cases"].items():
            case_ref = source_cases_by_id.get(case_id) or permuted_cases_by_id[case_id]
            updated_entry = permute_override_entry(case_ref, entry)
            CaseEventReview.model_validate(updated_entry)
            new_cases[case_id] = updated_entry
            if updated_entry != entry:
                overrides_updated += 1
        ov_data["cases"] = new_cases
        ov_data["identity_permutation_version"] = PERMUTATION_VERSION
        overrides_written = _atomic_write_text(
            target_ov_path, _dump_json(ov_data), dry_run=args.dry_run
        )

    # Update assets/voices/bindings.json idempotently (ONLY public_participant_id & display_name)
    target_bindings_path = repo_root / BINDINGS_REL
    src_bindings_path = (
        (baseline_repo / BINDINGS_REL)
        if baseline_repo and (baseline_repo / BINDINGS_REL).exists()
        else target_bindings_path
    )
    bindings_data = json.loads(src_bindings_path.read_text(encoding="utf-8"))
    bindings_rows_updated = 0
    for row in bindings_data["bindings"]:
        case_id = row["case_id"]
        uid = row["oracle_user_id"]
        permuted_case = permuted_cases_by_id[case_id]
        target_pub = permuted_case["public_participant_ids"][uid]
        target_name = next(
            u["display_name"] for u in permuted_case["users"] if u["user_id"] == uid
        )
        if row["public_participant_id"] != target_pub or row["display_name"] != target_name:
            row["public_participant_id"] = target_pub
            row["display_name"] = target_name
            bindings_rows_updated += 1

    GlobalVoiceBindingManifest.model_validate(bindings_data)
    bindings_written = _atomic_write_text(
        target_bindings_path, _dump_json(bindings_data), dry_run=args.dry_run
    )

    print(
        json.dumps(
            {
                "permutation_version": PERMUTATION_VERSION,
                "baseline_repo": str(baseline_repo) if baseline_repo else None,
                "dry_run": args.dry_run,
                "subset_counts": subset_counts,
                "total_cases": sum(subset_counts.values()),
                "cases_written": cases_written,
                "overrides_cases": len(ov_data["cases"]),
                "overrides_updated": overrides_updated,
                "overrides_written": overrides_written,
                "bindings_total": len(bindings_data["bindings"]),
                "bindings_rows_updated": bindings_rows_updated,
                "bindings_written": bindings_written,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
