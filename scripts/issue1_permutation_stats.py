import os
"""Compute Before vs After Issue #1 permutation statistics and R5 invariance checks across 800 cases and 3,200 bindings."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
from typing import Any

NEUTRAL_NAMES = ("Avery", "Blake", "Cameron", "Devon", "Emery", "Finley", "Gray")
DEFAULT_NAME_BY_ROLE = {
    "primary": "Avery",
    "live": "Blake",
    "extra1": "Cameron",
    "extra2": "Devon",
    "extra3": "Emery",
    "extra4": "Finley",
    "extra5": "Gray",
}
ROLES_ORDER = ("primary", "live", "extra1", "extra2", "extra3", "extra4", "extra5")
THIRD_PARTY_NAMES = ("Maya", "Leo", "Taylor", "Jordan")
THIRD_PARTY_RE = re.compile(r"\b(" + "|".join(THIRD_PARTY_NAMES) + r")\b")
PUB_LOWER_RE = re.compile(r"\b(p0[1-7])\b")
DOC_ID_RE = re.compile(r"\bDOC-MU-002-P0[12]\b")


def _load_cases(repo_root: Path) -> dict[str, tuple[str, dict[str, Any]]]:
    out: dict[str, tuple[str, dict[str, Any]]] = {}
    for subset in ("tool_free", "tool_augmented"):
        for path in sorted((repo_root / "cases" / subset).glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            out[data["case_id"]] = (subset, data)
    return out


def _public_id_map(case: dict[str, Any]) -> dict[str, str]:
    explicit = case.get("public_participant_ids")
    if explicit:
        return dict(explicit)
    return {u["user_id"]: f"p{i:02d}" for i, u in enumerate(case["users"], start=1)}


def _enrollment_order(case: dict[str, Any]) -> list[str]:
    explicit = case.get("enrollment_order")
    if explicit:
        return list(explicit)
    return [
        u["user_id"]
        for u in case["users"]
        if u.get("voice", {}).get("enrollment_status") == "enrolled"
    ]


def _count_third_party(obj: Any) -> Counter[str]:
    counts: Counter[str] = Counter()
    if isinstance(obj, str):
        counts.update(THIRD_PARTY_RE.findall(obj))
    elif isinstance(obj, list):
        for item in obj:
            counts.update(_count_third_party(item))
    elif isinstance(obj, dict):
        for val in obj.values():
            counts.update(_count_third_party(val))
    return counts


def _summarize_repo_side(cases: dict[str, tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    by_subset: dict[str, dict[str, Any]] = {}
    for subset_key in ("tool_free", "tool_augmented", "overall"):
        filtered = [
            data
            for subset, data in cases.values()
            if subset_key == "overall" or subset == subset_key
        ]
        n_cases = len(filtered)
        pub_primary_p01 = 0
        pub_live_p02 = 0
        enroll_1_2 = 0
        enroll_primary_1 = 0
        enroll_live_2 = 0
        enroll_eq_users = 0
        enroll_eq_pub = 0
        name_primary_avery = 0
        name_live_blake = 0
        full_shortcut_all = 0

        role_pub_dist: dict[str, Counter[str]] = {r: Counter() for r in ROLES_ORDER}
        role_enroll_dist: dict[str, Counter[int]] = {r: Counter() for r in ROLES_ORDER}
        role_name_dist: dict[str, Counter[str]] = {r: Counter() for r in ROLES_ORDER}
        by_group_size: dict[str, dict[str, int]] = defaultdict(
            lambda: {
                "cases": 0,
                "primary_p01": 0,
                "live_p02": 0,
                "enroll_primary_1": 0,
                "enroll_1_2": 0,
                "primary_avery": 0,
                "live_blake": 0,
            }
        )
        inv_n_sum = 0.0

        for c in filtered:
            users = c["users"]
            n_users = len(users)
            inv_n_sum += 1.0 / n_users
            gs = by_group_size[str(n_users)]
            gs["cases"] += 1

            pub_map = _public_id_map(c)
            enroll = _enrollment_order(c)
            enroll_rank = {uid: i for i, uid in enumerate(enroll, start=1)}
            names_by_uid = {u["user_id"]: u["display_name"] for u in users}
            users_order = [u["user_id"] for u in users]
            pub_asc_order = [
                uid for uid, _ in sorted(pub_map.items(), key=lambda kv: kv[1])
            ]

            if pub_map.get("primary") == "p01":
                pub_primary_p01 += 1
                gs["primary_p01"] += 1
            if pub_map.get("live") == "p02":
                pub_live_p02 += 1
                gs["live_p02"] += 1
            if enroll_rank.get("primary") == 1:
                enroll_primary_1 += 1
                gs["enroll_primary_1"] += 1
            if enroll_rank.get("live") == 2:
                enroll_live_2 += 1
            if (enroll_rank.get("primary"), enroll_rank.get("live")) == (1, 2):
                enroll_1_2 += 1
                gs["enroll_1_2"] += 1
            if enroll == users_order:
                enroll_eq_users += 1
            if enroll == pub_asc_order:
                enroll_eq_pub += 1
            if names_by_uid.get("primary") == "Avery":
                name_primary_avery += 1
                gs["primary_avery"] += 1
            if names_by_uid.get("live") == "Blake":
                name_live_blake += 1
                gs["live_blake"] += 1
            if (
                pub_map.get("primary") == "p01"
                and pub_map.get("live") == "p02"
                and (enroll_rank.get("primary"), enroll_rank.get("live")) == (1, 2)
                and names_by_uid.get("primary") == "Avery"
                and names_by_uid.get("live") == "Blake"
            ):
                full_shortcut_all += 1

            for r in ROLES_ORDER:
                if r in pub_map:
                    role_pub_dist[r][pub_map[r]] += 1
                if r in enroll_rank:
                    role_enroll_dist[r][enroll_rank[r]] += 1
                if r in names_by_uid:
                    role_name_dist[r][names_by_uid[r]] += 1

        by_subset[subset_key] = {
            "cases": n_cases,
            "uniform_expected_1_over_N_rate": round(inv_n_sum / n_cases, 6),
            "public_id": {
                "primary_is_p01": {"count": pub_primary_p01, "rate": round(pub_primary_p01 / n_cases, 6)},
                "live_is_p02": {"count": pub_live_p02, "rate": round(pub_live_p02 / n_cases, 6)},
                "by_role": {r: dict(sorted(role_pub_dist[r].items())) for r in ROLES_ORDER},
            },
            "enrollment_order": {
                "primary_rank_1": {"count": enroll_primary_1, "rate": round(enroll_primary_1 / n_cases, 6)},
                "live_rank_2": {"count": enroll_live_2, "rate": round(enroll_live_2 / n_cases, 6)},
                "primary_1_and_live_2": {"count": enroll_1_2, "rate": round(enroll_1_2 / n_cases, 6)},
                "equals_users_order": {"count": enroll_eq_users, "rate": round(enroll_eq_users / n_cases, 6)},
                "equals_public_id_asc_order": {"count": enroll_eq_pub, "rate": round(enroll_eq_pub / n_cases, 6)},
                "by_role_rank": {
                    r: {str(k): v for k, v in sorted(role_enroll_dist[r].items())}
                    for r in ROLES_ORDER
                },
            },
            "display_name": {
                "primary_is_Avery": {"count": name_primary_avery, "rate": round(name_primary_avery / n_cases, 6)},
                "live_is_Blake": {"count": name_live_blake, "rate": round(name_live_blake / n_cases, 6)},
                "by_role": {r: dict(sorted(role_name_dist[r].items())) for r in ROLES_ORDER},
            },
            "full_joint_shortcut_primary_live": {
                "count": full_shortcut_all,
                "rate": round(full_shortcut_all / n_cases, 6),
            },
            "by_group_size": {
                k: dict(v) for k, v in sorted(by_group_size.items(), key=lambda kv: int(kv[0]))
            },
        }
    return by_subset


def _stratified_binary_independence(
    a_flags: list[bool], b_flags: list[bool], strata: list[int]
) -> dict[str, Any]:
    n = len(a_flags)
    n11 = sum(1 for a, b in zip(a_flags, b_flags) if a and b)
    n10 = sum(1 for a, b in zip(a_flags, b_flags) if a and not b)
    n01 = sum(1 for a, b in zip(a_flags, b_flags) if not a and b)
    n00 = sum(1 for a, b in zip(a_flags, b_flags) if not a and not b)
    exp_strat = 0.0
    cmh_num = 0.0
    cmh_den = 0.0
    by_n: dict[str, dict[str, Any]] = {}
    for s_val in sorted(set(strata)):
        idx = [i for i, s in enumerate(strata) if s == s_val]
        nk = len(idx)
        a_k = sum(1 for i in idx if a_flags[i])
        b_k = sum(1 for i in idx if b_flags[i])
        ab_k = sum(1 for i in idx if a_flags[i] and b_flags[i])
        ek = (a_k * b_k) / nk
        exp_strat += ek
        cmh_num += ab_k - ek
        if nk > 1:
            cmh_den += (a_k * (nk - a_k) * b_k * (nk - b_k)) / (nk * nk * (nk - 1))
        by_n[str(s_val)] = {
            "n": nk,
            "observed_joint": ab_k,
            "expected_joint_given_N": round(ek, 2),
        }
    cmh_chi2 = (cmh_num * cmh_num / cmh_den) if cmh_den else 0.0
    return {
        "n": n,
        "contingency_11_10_01_00": [n11, n10, n01, n00],
        "observed_joint_count": n11,
        "observed_joint_rate": round(n11 / n, 6),
        "stratified_expected_joint_count": round(exp_strat, 2),
        "stratified_expected_joint_rate": round(exp_strat / n, 6),
        "cmh_chi2_1df": round(cmh_chi2, 4),
        "by_group_size": by_n,
    }


def _binary_independence(a_flags: list[bool], b_flags: list[bool]) -> dict[str, Any]:
    n = len(a_flags)
    n11 = sum(1 for a, b in zip(a_flags, b_flags) if a and b)
    n10 = sum(1 for a, b in zip(a_flags, b_flags) if a and not b)
    n01 = sum(1 for a, b in zip(a_flags, b_flags) if not a and b)
    n00 = sum(1 for a, b in zip(a_flags, b_flags) if not a and not b)
    pa = (n11 + n10) / n
    pb = (n11 + n01) / n
    expected_11 = n * pa * pb
    denom = math.sqrt((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00))
    phi = ((n11 * n00) - (n10 * n01)) / denom if denom else 0.0
    chi2 = n * (phi ** 2)
    return {
        "n": n,
        "contingency_11_10_01_00": [n11, n10, n01, n00],
        "p_a": round(pa, 6),
        "p_b": round(pb, 6),
        "observed_joint_rate": round(n11 / n, 6),
        "expected_joint_rate_if_independent": round(pa * pb, 6),
        "expected_joint_count_if_independent": round(expected_11, 2),
        "phi_correlation": round(phi, 6),
        "chi2_1df": round(chi2, 4),
    }


def _independence_checks(after_cases: dict[str, tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    ordered = [data for _, (_, data) in sorted(after_cases.items())]
    f_pub_p01 = [_public_id_map(c)["primary"] == "p01" for c in ordered]
    f_enr_r1 = [_enrollment_order(c)[0] == "primary" for c in ordered]
    f_nam_av = [
        next(u["display_name"] for u in c["users"] if u["user_id"] == "primary") == "Avery"
        for c in ordered
    ]
    strata_n = [len(c["users"]) for c in ordered]

    slot_pub_eq_enr = 0
    slot_pub_eq_def = 0
    slot_enr_eq_def = 0
    slot_nam_eq_def = 0
    total_slots = 0
    for c in ordered:
        pub = _public_id_map(c)
        enr = _enrollment_order(c)
        enr_rank = {uid: i for i, uid in enumerate(enr, start=1)}
        for idx, u in enumerate(c["users"], start=1):
            uid = u["user_id"]
            total_slots += 1
            pub_idx = int(pub[uid][1:])
            if pub_idx == enr_rank[uid]:
                slot_pub_eq_enr += 1
            if pub_idx == idx:
                slot_pub_eq_def += 1
            if enr_rank[uid] == idx:
                slot_enr_eq_def += 1
            if u["display_name"] == DEFAULT_NAME_BY_ROLE[uid]:
                slot_nam_eq_def += 1

    triple_primary = sum(1 for a, b, c in zip(f_pub_p01, f_enr_r1, f_nam_av) if a and b and c)
    return {
        "perm1_primary_p01_vs_perm2_primary_rank1": _binary_independence(f_pub_p01, f_enr_r1),
        "perm1_vs_perm2_stratified_by_N": _stratified_binary_independence(f_pub_p01, f_enr_r1, strata_n),
        "perm1_primary_p01_vs_perm3_primary_Avery": _binary_independence(f_pub_p01, f_nam_av),
        "perm2_primary_rank1_vs_perm3_primary_Avery": _binary_independence(f_enr_r1, f_nam_av),
        "triple_primary_p01_rank1_Avery": {
            "observed_count": triple_primary,
            "observed_rate": round(triple_primary / len(ordered), 6),
            "expected_independent_count": round(
                len(ordered)
                * (sum(f_pub_p01) / len(ordered))
                * (sum(f_enr_r1) / len(ordered))
                * (sum(f_nam_av) / len(ordered)),
                2,
            ),
        },
        "all_slots_3200": {
            "total_slots": total_slots,
            "pub_rank_equals_enroll_rank": {
                "count": slot_pub_eq_enr,
                "rate": round(slot_pub_eq_enr / total_slots, 6),
                "expected_uniform_rate": round(len(ordered) / total_slots, 6),
            },
            "pub_rank_equals_user_index": {
                "count": slot_pub_eq_def,
                "rate": round(slot_pub_eq_def / total_slots, 6),
            },
            "enroll_rank_equals_user_index": {
                "count": slot_enr_eq_def,
                "rate": round(slot_enr_eq_def / total_slots, 6),
            },
            "display_name_equals_default": {
                "count": slot_nam_eq_def,
                "rate": round(slot_nam_eq_def / total_slots, 6),
                "expected_uniform_rate": round(1 / 7, 6),
            },
        },
    }


def _verify_invariances(
    before_repo: Path,
    after_repo: Path,
    before_cases: dict[str, tuple[str, dict[str, Any]]],
    after_cases: dict[str, tuple[str, dict[str, Any]]],
) -> dict[str, Any]:
    protected_event_fields = (
        "event_id",
        "actor_id",
        "action",
        "trigger",
        "overlap_allowed",
        "max_delay_ms",
        "grant_effects",
        "presence_effects",
        "thread_id",
        "speech_act",
        "fixed_utterance_exact",
        "urgency",
        "addressee",
    )
    stage2_mismatches = 0
    user_voice_persona_mismatches = 0
    env_struct_mismatches = 0
    third_party_mismatches = 0
    stale_pub_id_mismatches = 0
    doc_id_mismatches = 0
    third_party_totals_before: Counter[str] = Counter()
    third_party_totals_after: Counter[str] = Counter()

    for cid, (_, b_case) in sorted(before_cases.items()):
        _, a_case = after_cases[cid]
        if [e["event_id"] for e in b_case["events"]] != [e["event_id"] for e in a_case["events"]]:
            stage2_mismatches += 1
        for be, ae in zip(b_case["events"], a_case["events"]):
            for f in protected_event_fields:
                if be.get(f) != ae.get(f):
                    stage2_mismatches += 1
        for bu, au in zip(b_case["users"], a_case["users"]):
            for uf in ("user_id", "role", "voice", "persona"):
                if bu.get(uf) != au.get(uf):
                    user_voice_persona_mismatches += 1
        for ef in ("domain", "fixture_id", "resources", "tool_names", "authorization_mode"):
            if b_case["environment"].get(ef) != a_case["environment"].get(ef):
                env_struct_mismatches += 1

        btp = _count_third_party(b_case)
        atp = _count_third_party(a_case)
        third_party_totals_before.update(btp)
        third_party_totals_after.update(atp)
        if btp != atp:
            third_party_mismatches += 1

        # Verify public_id consistency in the 3 scenarios with embedded p01/p02 & DOC-MU-002-P01/P02
        pub_map = _public_id_map(a_case)
        if cid.startswith("healthcare_care_02_"):
            pk_text = " ".join(a_case["users"][0]["private_knowledge"])
            expected_code = pub_map["primary"]
            found = PUB_LOWER_RE.findall(pk_text)
            if found != [expected_code]:
                stale_pub_id_mismatches += 1
        elif cid.startswith("housing_location_05_"):
            pids = a_case["environment"]["initial_state"]["property_searches"]["HOME-MU-005"]["business_state"]["public_ids"]
            if pids != {"primary": pub_map["primary"], "live": pub_map["live"]}:
                stale_pub_id_mismatches += 1
        elif cid.startswith("travel_identity_02_"):
            init = a_case["environment"]["initial_state"]
            docs = init["traveler_documents"]
            directory = init["document_cases"]["DOC-MU-002"]["business_state"]["traveler_record_directory"]
            if (
                docs["DOC-MU-002-P01"]["owner_public_id"] != pub_map["primary"]
                or docs["DOC-MU-002-P02"]["owner_public_id"] != pub_map["live"]
                or directory[0]["owner_public_id"] != pub_map["primary"]
                or directory[1]["owner_public_id"] != pub_map["live"]
            ):
                stale_pub_id_mismatches += 1
            b_docs = DOC_ID_RE.findall(json.dumps(b_case))
            a_docs = DOC_ID_RE.findall(json.dumps(a_case))
            if b_docs != a_docs or not a_docs:
                doc_id_mismatches += 1
        else:
            # No other case should contain lowercase \bp0[1-7]\b outside permutation metadata
            stripped = {k: v for k, v in a_case.items() if k != "public_participant_ids"}
            if isinstance(stripped.get("task_contract_revision"), dict):
                stripped["task_contract_revision"] = {
                    k: v for k, v in stripped["task_contract_revision"].items() if k != "identity_permutation"
                }
            if PUB_LOWER_RE.search(json.dumps(stripped)):
                stale_pub_id_mismatches += 1

    # Verify all 3,200 bindings
    b_bind = json.loads((before_repo / "assets/voices/bindings.json").read_text(encoding="utf-8"))
    a_bind = json.loads((after_repo / "assets/voices/bindings.json").read_text(encoding="utf-8"))
    preserved_binding_fields = (
        "case_id",
        "oracle_user_id",
        "role",
        "voice_id",
        "voice_catalog_id",
        "source_id",
        "source_speaker_id",
        "reference_audio_sha256",
        "locale",
        "accent",
        "gender_presentation",
        "age_band",
        "persona_voice_profile",
    )
    binding_invariant_mismatches = 0
    binding_alignment_mismatches = 0
    for br, ar in zip(b_bind["bindings"], a_bind["bindings"]):
        for bf in preserved_binding_fields:
            if br.get(bf) != ar.get(bf):
                binding_invariant_mismatches += 1
        _, ac = after_cases[ar["case_id"]]
        expected_pub = _public_id_map(ac)[ar["oracle_user_id"]]
        expected_name = next(
            u["display_name"] for u in ac["users"] if u["user_id"] == ar["oracle_user_id"]
        )
        if ar["public_participant_id"] != expected_pub or ar["display_name"] != expected_name:
            binding_alignment_mismatches += 1

    # Verify overrides invariance
    ov_rel = "runtime/core/src/experiments/tau_multiuser_voice/reviewed_event_overrides_v08.json"
    b_ov = json.loads((before_repo / ov_rel).read_text(encoding="utf-8"))
    a_ov = json.loads((after_repo / ov_rel).read_text(encoding="utf-8"))
    override_structural_mismatches = 0
    for cid, bc in b_ov["cases"].items():
        ac = a_ov["cases"][cid]
        for ber, aer in zip(bc["event_reviews"], ac["event_reviews"]):
            br_ev, ar_ev = ber["revised_event"], aer["revised_event"]
            for ef in (
                "event_id",
                "actor_id",
                "action",
                "trigger",
                "addressee",
                "fixed_utterance_exact",
                "urgency",
                "overlap_allowed",
                "max_delay_ms",
                "thread_id",
                "speech_act",
            ):
                if br_ev.get(ef) != ar_ev.get(ef):
                    override_structural_mismatches += 1

    return {
        "cases_checked": len(before_cases),
        "bindings_checked": len(a_bind["bindings"]),
        "overrides_checked": len(a_ov["cases"]),
        "stage2_mismatches": stage2_mismatches,
        "user_voice_persona_mismatches": user_voice_persona_mismatches,
        "environment_structural_mismatches": env_struct_mismatches,
        "binding_invariant_mismatches": binding_invariant_mismatches,
        "binding_case_alignment_mismatches": binding_alignment_mismatches,
        "override_structural_mismatches": override_structural_mismatches,
        "stale_public_id_mismatches": stale_pub_id_mismatches,
        "doc_mu_002_p01_p02_mismatches": doc_id_mismatches,
        "third_party_name_mismatches": third_party_mismatches,
        "third_party_name_counts_before": dict(sorted(third_party_totals_before.items())),
        "third_party_name_counts_after": dict(sorted(third_party_totals_after.items())),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--before-repo",
        type=Path,
        default=Path(os.environ.get("MUBENCH_BASELINE_REPO", ".")),
    )
    parser.add_argument(
        "--after-repo",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )
    args = parser.parse_args()

    before_repo = args.before_repo.resolve()
    after_repo = args.after_repo.resolve()
    output_path = (args.output or (after_repo / "outputs/issue1_before_after_stats.json")).resolve()

    before_cases = _load_cases(before_repo)
    after_cases = _load_cases(after_repo)
    if set(before_cases) != set(after_cases):
        raise RuntimeError("Case ID mismatch between before and after repos")

    report = {
        "before_repo": str(before_repo),
        "after_repo": str(after_repo),
        "before": _summarize_repo_side(before_cases),
        "after": _summarize_repo_side(after_cases),
        "independence_after": _independence_checks(after_cases),
        "invariances": _verify_invariances(before_repo, after_repo, before_cases, after_cases),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Assert all R5 invariances hold with zero mismatches
    inv = report["invariances"]
    zero_keys = [
        "stage2_mismatches",
        "user_voice_persona_mismatches",
        "environment_structural_mismatches",
        "binding_invariant_mismatches",
        "binding_case_alignment_mismatches",
        "override_structural_mismatches",
        "stale_public_id_mismatches",
        "doc_mu_002_p01_p02_mismatches",
        "third_party_name_mismatches",
    ]
    failed = {k: inv[k] for k in zero_keys if inv[k] != 0}
    if failed:
        raise SystemExit(f"R5 invariance check failed: {failed}")

    print(
        json.dumps(
            {
                "output": str(output_path),
                "before_overall_summary": {
                    "primary_p01": report["before"]["overall"]["public_id"]["primary_is_p01"],
                    "live_p02": report["before"]["overall"]["public_id"]["live_is_p02"],
                    "enroll_1_2": report["before"]["overall"]["enrollment_order"]["primary_1_and_live_2"],
                    "primary_Avery": report["before"]["overall"]["display_name"]["primary_is_Avery"],
                    "live_Blake": report["before"]["overall"]["display_name"]["live_is_Blake"],
                    "full_joint_shortcut": report["before"]["overall"]["full_joint_shortcut_primary_live"],
                },
                "after_overall_summary": {
                    "uniform_expected_1_over_N_rate": report["after"]["overall"]["uniform_expected_1_over_N_rate"],
                    "primary_p01": report["after"]["overall"]["public_id"]["primary_is_p01"],
                    "live_p02": report["after"]["overall"]["public_id"]["live_is_p02"],
                    "enroll_1_2": report["after"]["overall"]["enrollment_order"]["primary_1_and_live_2"],
                    "enroll_eq_users": report["after"]["overall"]["enrollment_order"]["equals_users_order"],
                    "enroll_eq_pub": report["after"]["overall"]["enrollment_order"]["equals_public_id_asc_order"],
                    "primary_Avery": report["after"]["overall"]["display_name"]["primary_is_Avery"],
                    "live_Blake": report["after"]["overall"]["display_name"]["live_is_Blake"],
                    "full_joint_shortcut": report["after"]["overall"]["full_joint_shortcut_primary_live"],
                },
                "independence_after": report["independence_after"],
                "invariances": report["invariances"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
