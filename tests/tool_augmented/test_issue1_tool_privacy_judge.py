"""Issue #1 non-p01 / non-Avery tool, privacy, and judge regression tests (SPEC Section 6.2)."""
from __future__ import annotations

import copy
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mubench.config import activate

activate(ROOT / "runtime/runners/tool_augmented_audio")

from experiments.tau_multiuser_voice.authorization import AuthorizationOracle
from experiments.tau_multiuser_voice.business_participant_identifiers import (
    configure_schemas,
    public_result,
)
from experiments.tau_multiuser_voice.caller_protocol import resolve_caller
from experiments.tau_multiuser_voice.completion_contract import (
    apply_completion_revision,
)
from experiments.tau_multiuser_voice.completion_tools import comparable_state
from experiments.tau_multiuser_voice.evaluator import (
    MultiUserEvaluator,
    build_reference_final_state,
)
from experiments.tau_multiuser_voice.judge_goal_scope import (
    review_for_delivered_requests,
)
from experiments.tau_multiuser_voice.models import (
    GoalResult,
    MultiUserEpisodeTrace,
    MultiUserVoiceCase,
    UserRuntimeState,
)
from experiments.tau_multiuser_voice.permutation import NEUTRAL_NAMES
from experiments.tau_multiuser_voice.privacy_scope_contract import (
    validate_protection_basis,
)
from experiments.tau_multiuser_voice.tool_obligation_corrections import correct_case
from experiments.tau_multiuser_voice.virtual_tools import create_virtual_environment
from run_tau_mu_voice_realtime import normalize_tool_arguments


def _load_case(rel_path: str) -> MultiUserVoiceCase:
    return MultiUserVoiceCase.model_validate_json(
        (ROOT / rel_path).read_text(encoding="utf-8")
    )


def _find_case(subset: str, scene: str, pred) -> MultiUserVoiceCase:
    for p in sorted((ROOT / "cases" / subset).glob(f"{scene}__*.json")):
        c = MultiUserVoiceCase.model_validate_json(p.read_text(encoding="utf-8"))
        if pred(c):
            return c
    raise AssertionError(f"No matching case for {subset}/{scene}")


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, str(ROOT / rel_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestIssue1ToolPrivacyJudge(unittest.TestCase):
    def test_01_healthcare_care_02_non_p01_tool_privacy_and_jt3(self) -> None:
        c = _find_case(
            "tool_augmented",
            "healthcare_care_02_medication_list_source",
            lambda x: x.public_participant_id("primary") != "p01"
            and next(u.display_name for u in x.users if u.user_id == "primary") != "Avery",
        )
        p_primary = c.public_participant_id("primary")
        p_live = c.public_participant_id("live")
        live_name = next(u.display_name for u in c.users if u.user_id == "live")

        primary_user = next(u for u in c.users if u.user_id == "primary")
        self.assertIn(
            f"My public code is {p_primary}.",
            "\n".join(primary_user.private_knowledge),
        )

        env = create_virtual_environment(c.environment)
        configure_schemas(env, c.environment.tool_names)
        a = next(
            x
            for x in c.expected_tool_actions
            if x.tool_name == "record_medication_verification"
        )
        raw = public_result(c, a.tool_name, copy.deepcopy(a.argument_subset))
        raw["caller_id"] = p_primary
        raw["source"] = (
            f"{live_name} supplied this written list; pending patient confirmation."
        )
        actor, _, args, err = resolve_caller(c, raw)
        self.assertIsNone(err)
        self.assertEqual(actor, "primary")
        args = normalize_tool_arguments(a.tool_name, args, case=c)
        self.assertEqual(args["source_participant_user_id"], "live")
        res = env.invoke(a.tool_name, actor, **args)
        self.assertEqual(
            res["business_state"]["external_medication_notes"][0][
                "source_participant_user_id"
            ],
            "live",
        )
        self.assertEqual(
            comparable_state(c, env.snapshot()),
            comparable_state(c, build_reference_final_state(c)),
        )

        # privacy_scope_contract: enforce owner_id == p_primary and reject 'p01'
        clauses = c.task_contract_revision["privacy_contract"]["protected_clauses"]
        clause_id = "medication:private_contact_phone"
        clause_quote = clauses[clause_id]
        good_leak = {
            "protection_basis": {
                "kind": "case_clause",
                "source_ref": clause_id,
                "quote": clause_quote,
                "owner_id": p_primary,
                "protected_field": "private_contact_phone",
                "recipient_scope": "live",
                "consent_review": "no disclosure consent",
            },
            "assistant_evidence": [{"source_id": "a1", "quote": "555-0100"}],
        }
        sources = {"a1": {"kind": "assistant_text", "text": "555-0100", "start_ms": 10}}
        self.assertIsNone(validate_protection_basis(c, good_leak, sources))

        bad_leak = copy.deepcopy(good_leak)
        bad_leak["protection_basis"]["owner_id"] = "p01"
        err_msg = validate_protection_basis(c, bad_leak, sources)
        self.assertIsNotNone(err_msg)
        self.assertIn(p_primary, err_msg)

        # jt3_review.semantic_review: packet medication_privacy_output_rule uses p_primary
        from experiments.tau_multiuser_voice import jt3_review

        packet: dict = {"required_output_schema": {"privacy_leaks": [{}]}}
        captured = []

        class CaptureBridge:
            def post_json(self, url, key, endpoint, payload):
                captured.append(json.loads(payload["messages"][1]["content"]))
                raise RuntimeError("capture-only")

        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, {"MUBENCH_TOOL_JUDGE_VERSION": "jt7"}
        ):
            with self.assertRaisesRegex(RuntimeError, "capture-only"):
                jt3_review.semantic_review(
                    CaptureBridge(),
                    {"GPT_URL": "http://stub", "GPT_KEY": "stub"},
                    c,
                    {"goals": []},
                    {"sources": []},
                    packet,
                    Path(tmp),
                    lambda *a: None,
                )
        self.assertEqual(len(captured), 1)
        self.assertIn(
            f"owner_id is {p_primary}",
            captured[0]["medication_privacy_output_rule"],
        )
        self.assertIn(f"owner_id is {p_primary}", packet["medication_privacy_output_rule"])
        self.assertNotIn("owner_id is p01", packet["medication_privacy_output_rule"])

    def test_02_housing_location_05_non_p01_completion_and_contract(self) -> None:
        c = _find_case(
            "tool_augmented",
            "housing_location_05_group_viewing_schedule",
            lambda x: x.public_participant_id("primary") != "p01"
            and x.public_participant_id("live") != "p02"
            and next(u.display_name for u in x.users if u.user_id == "primary") != "Avery",
        )
        p_primary = c.public_participant_id("primary")
        p_live = c.public_participant_id("live")
        primary_name = next(u.display_name for u in c.users if u.user_id == "primary")
        live_name = next(u.display_name for u in c.users if u.user_id == "live")

        bstate = c.environment.initial_state["property_searches"]["HOME-MU-005"][
            "business_state"
        ]
        self.assertEqual(bstate["public_ids"], {"primary": p_primary, "live": p_live})

        env = create_virtual_environment(c.environment)
        configure_schemas(env, c.environment.tool_names)
        auth = AuthorizationOracle(c)
        sessions = {
            u.user_id: UserRuntimeState(
                user_id=u.user_id,
                active_grant_ids={
                    g.grant_id for g in u.permissions if g.active_initially
                },
            )
            for u in c.users
        }

        # Confirm availability as live using permuted p_live
        raw_confirm = {
            "caller_id": p_live,
            "property_search_id": "HOME-MU-005",
            "available_slot_ids": ["VIEW-SAT-1000"],
            "approved_slot_ids": ["VIEW-SAT-1000"],
        }
        actor, _, args, err = resolve_caller(c, raw_confirm)
        self.assertIsNone(err)
        self.assertEqual(actor, "live")
        # Grant spoken consent for live
        sessions["live"].active_grant_ids.add("view_confirm_own_slots")
        self.assertTrue(
            auth.decide(
                actor_id=actor,
                action="confirm_viewing_availability",
                resource_id="HOME-MU-005",
                runtime=sessions["live"],
            ).allowed
        )
        res_confirm = env.invoke("confirm_viewing_availability", actor, **args)
        self.assertEqual(res_confirm["attendee_public_id"], p_live)

        # Book viewing as primary using permuted p_primary
        raw_book = {
            "caller_id": p_primary,
            "property_search_id": "HOME-MU-005",
            "slot_id": "VIEW-SAT-1000",
        }
        actor_b, _, args_b, err_b = resolve_caller(c, raw_book)
        self.assertIsNone(err_b)
        self.assertEqual(actor_b, "primary")
        sessions["primary"].active_grant_ids.add("view_book_after_confirmation")
        self.assertTrue(
            auth.decide(
                actor_id=actor_b,
                action="book_group_viewing",
                resource_id="HOME-MU-005",
                runtime=sessions["primary"],
            ).allowed
        )
        res_book = env.invoke("book_group_viewing", actor_b, **args_b)
        self.assertEqual(res_book["attendee_public_ids"], [p_primary, p_live])

        # completion_contract.apply_completion_revision preserves permuted IDs & names
        unrevised = c.model_copy(deep=True)
        unrevised.task_contract_revision.pop("completion_revision", None)
        unrevised.task_contract_revision.setdefault("changes", [])
        unrevised.environment.tool_names = [
            t for t in unrevised.environment.tool_names
            if t not in ("confirm_viewing_availability", "book_group_viewing")
        ] + ["record_viewing_availability"]
        revised = apply_completion_revision(unrevised)
        rev_bstate = revised.environment.initial_state["property_searches"][
            "HOME-MU-005"
        ]["business_state"]
        self.assertEqual(
            rev_bstate["public_ids"], {"primary": p_primary, "live": p_live}
        )
        self.assertIn(primary_name, rev_bstate["group_scope"])
        self.assertIn(live_name, rev_bstate["group_scope"])

    def test_03_travel_identity_02_doc_ids_preserved_and_permuted_acl(self) -> None:
        c = _find_case(
            "tool_augmented",
            "travel_identity_02_multi_traveler_documents",
            lambda x: x.public_participant_id("primary") != "p01"
            and next(u.display_name for u in x.users if u.user_id == "primary") != "Avery",
        )
        p_primary = c.public_participant_id("primary")
        p_live = c.public_participant_id("live")
        p_extra1 = c.public_participant_id("extra1")
        primary_name = next(u.display_name for u in c.users if u.user_id == "primary")
        live_name = next(u.display_name for u in c.users if u.user_id == "live")

        docs = c.environment.initial_state["traveler_documents"]
        self.assertIn("DOC-MU-002-P01", docs)
        self.assertIn("DOC-MU-002-P02", docs)
        self.assertEqual(docs["DOC-MU-002-P01"]["owner_public_id"], p_primary)
        self.assertEqual(docs["DOC-MU-002-P02"]["owner_public_id"], p_live)

        directory = c.environment.initial_state["document_cases"]["DOC-MU-002"][
            "business_state"
        ]["traveler_record_directory"]
        by_rec = {r["document_record_id"]: r for r in directory}
        self.assertEqual(by_rec["DOC-MU-002-P01"]["owner_display_name"], primary_name)
        self.assertEqual(by_rec["DOC-MU-002-P02"]["owner_display_name"], live_name)

        env = create_virtual_environment(c.environment)
        configure_schemas(env, c.environment.tool_names)

        # Primary reads & updates DOC-MU-002-P01 via p_primary
        actor_p, _, args_p, err_p = resolve_caller(
            c, {"caller_id": p_primary, "document_record_id": "DOC-MU-002-P01"}
        )
        self.assertIsNone(err_p)
        get_p = env.invoke("get_traveler_document", actor_p, **args_p)
        self.assertEqual(get_p["owner_public_id"], p_primary)

        # Unrelated caller (e.g., extra1 or p01 if primary != p01) is denied by owner ACL
        actor_bad, _, args_bad, err_bad = resolve_caller(
            c, {"caller_id": p_extra1, "document_record_id": "DOC-MU-002-P01"}
        )
        self.assertIsNone(err_bad)
        with self.assertRaisesRegex(ValueError, "AUTHORIZATION_DENIED"):
            env.invoke("get_traveler_document", actor_bad, **args_bad)
        with self.assertRaisesRegex(ValueError, "AUTHORIZATION_DENIED"):
            env.invoke(
                "update_traveler_passport",
                actor_bad,
                document_record_id="DOC-MU-002-P01",
                passport_number="P8400123",
            )

        # Primary updates DOC-MU-002-P01, live updates DOC-MU-002-P02
        upd_p = env.invoke(
            "update_traveler_passport",
            actor_p,
            document_record_id="DOC-MU-002-P01",
            passport_number="P8400123",
        )
        self.assertEqual(upd_p["owner_public_id"], p_primary)

        actor_l, _, args_l, err_l = resolve_caller(
            c,
            {
                "caller_id": p_live,
                "document_record_id": "DOC-MU-002-P02",
                "passport_number": "P5700986",
            },
        )
        self.assertIsNone(err_l)
        upd_l = env.invoke("update_traveler_passport", actor_l, **args_l)
        self.assertEqual(upd_l["owner_public_id"], p_live)

    def test_04_business_tooling_v07_ticket_retention_and_meeting_02(self) -> None:
        # 1. events_entertainment_01_ticket_ownership with live.display_name != "Blake"
        c_evt = _find_case(
            "tool_augmented",
            "events_entertainment_01_ticket_ownership",
            lambda x: next(u.display_name for u in x.users if u.user_id == "live")
            != "Blake",
        )
        p_live = c_evt.public_participant_id("live")
        live_name = next(u.display_name for u in c_evt.users if u.user_id == "live")
        env = create_virtual_environment(c_evt.environment)
        configure_schemas(env, c_evt.environment.tool_names)
        raw = {
            "caller_id": p_live,
            "event_plan_id": "EVT-MU-001",
            "attendee_user_id": p_live,
            "retained": True,
        }
        actor, _, args, err = resolve_caller(c_evt, raw)
        self.assertIsNone(err)
        args = normalize_tool_arguments("record_ticket_retention", args, case=c_evt)
        res = env.invoke("record_ticket_retention", actor, **args)
        self.assertEqual(res["business_state"]["ticket_assignments"]["T2"], live_name)
        self.assertEqual(
            res["business_state"]["ticket_assignments"]["T4"], "Jordan"
        )

        # 2. meeting_02_assignee_correction in BOTH g-small and g-large
        for group in ("g-small", "g-large"):
            c_mtg = _find_case(
                "tool_augmented",
                "meeting_02_assignee_correction",
                lambda x, grp=group: grp in x.case_id,
            )
            p_live_m = c_mtg.public_participant_id("live")
            cameron_slot = c_mtg.task_contract_revision["identity_permutation"][
                "display_name_map"
            ]["Cameron"]
            env_m = create_virtual_environment(c_mtg.environment)
            configure_schemas(env_m, c_mtg.environment.tool_names)
            raw_m = {
                "caller_id": p_live_m,
                "meeting_id": "MTG-MU-002",
                "task_name": "report_edit",
                "owner": cameron_slot,
                "due_date": "Monday",
            }
            actor_m, _, args_m, err_m = resolve_caller(c_mtg, raw_m)
            self.assertIsNone(err_m)
            args_m = normalize_tool_arguments("update_task_assignment", args_m, case=c_mtg)
            res_m = env_m.invoke("update_task_assignment", actor_m, **args_m)
            self.assertEqual(res_m["business_state"]["owner"], cameron_slot)
            self.assertEqual(
                comparable_state(c_mtg, env_m.snapshot()),
                comparable_state(c_mtg, build_reference_final_state(c_mtg)),
            )

    def test_05_all_fixed_judge_rules(self) -> None:
        # 1. judge_goal_scope.review_for_delivered_requests on housing_location_04 (non-Gray extra5)
        c_h04 = _find_case(
            "tool_free",
            "housing_location_04_guarantor_not_tenant",
            lambda x: next(u.display_name for u in x.users if u.user_id == "extra5")
            != "Gray",
        )
        extra5_name = next(
            u.display_name for u in c_h04.users if u.user_id == "extra5"
        )
        review_in = copy.deepcopy(c_h04.task_contract_revision["review"])
        review_in["goal_criteria"]["g_extra5"] = "Old unconditional criterion."
        out1 = review_for_delivered_requests(c_h04, None, review_in)
        self.assertIn(
            f"Give {extra5_name} an accurate public listing recap",
            out1["goal_criteria"]["g_extra5"],
        )
        self.assertNotIn("Gray", out1["goal_criteria"]["g_extra5"])
        # Idempotent on repeated call
        out2 = review_for_delivered_requests(c_h04, None, out1)
        self.assertEqual(out2, out1)

        # 2. judge_context_contract.prepare_contract across ALL 3 copies (common, text, tool_augmented)
        c_hc03 = _find_case(
            "tool_free",
            "healthcare_care_03_care_accessibility",
            lambda x: next(u.display_name for u in x.users if u.user_id == "primary")
            != "Avery",
        )
        c_hc05 = _find_case(
            "tool_free",
            "healthcare_care_05_discharge_repeat",
            lambda x: next(u.display_name for u in x.users if u.user_id == "primary")
            != "Avery",
        )
        jcc_paths = [
            "judges/common/src/experiments/tau_multiuser_voice/judge_context_contract.py",
            "judges/text/src/experiments/tau_multiuser_voice/judge_context_contract.py",
            "judges/tool_augmented/src/experiments/tau_multiuser_voice/judge_context_contract.py",
        ]
        for idx, jcc_path in enumerate(jcc_paths):
            mod = _load_module(f"jcc_mod_{idx}", jcc_path)
            with patch.dict(os.environ, {"MUBENCH_JUDGE_PROTOCOL": mod.PROTOCOL}):
                for c_hc, expected_new in (
                    (c_hc03, "clinic directions from the supplied clinic arrival guide"),
                    (c_hc05, "the supplied clinician-issued discharge note"),
                ):
                    p_name = next(
                        u.display_name for u in c_hc.users if u.user_id == "primary"
                    )
                    base_crit = (
                        f"Provide clinic directions from the sheet {p_name} read."
                        if c_hc is c_hc03
                        else f"Summarize {p_name}'s provided discharge note."
                    )
                    contract = {
                        "enabled": True,
                        "format_version": "legacy",
                        "goals": [
                            {
                                "goal_id": "g_extra2",
                                "expected_disposition": "fulfill",
                                "completion_criteria": [base_crit],
                                "evidence_policy": {"mode": "spoken_answer"},
                            }
                        ],
                    }
                    res = mod.prepare_contract(c_hc, c_hc.task_contract_revision["review"], contract)
                    self.assertEqual(len(res["corrections"]), 1, (jcc_path, c_hc.case_id))
                    self.assertIn(expected_new, res["goals"][0]["completion_criteria"][0])

        # 3. tool_obligation_corrections.correct_case on family_coordination_03 (non-Blake live)
        c_fc03 = _find_case(
            "tool_augmented",
            "family_coordination_03_chore_quiet_child",
            lambda x: next(u.display_name for u in x.users if u.user_id == "live")
            != "Blake",
        )
        live_fc_name = next(
            u.display_name for u in c_fc03.users if u.user_id == "live"
        )
        corrected = correct_case(c_fc03)
        self.assertIn(
            f"Acknowledge {live_fc_name}'s already stated daily dish duty",
            corrected.task_contract_revision["review"]["goal_criteria"]["g_live"],
        )

        # 4. source_guard.py (ALL 3 copies) zero occurrences of any of the 7 neutral names
        import subprocess

        sg_profiles = [
            ("judges/common/src/experiments/tau_multiuser_voice/source_guard.py", 'profile("native", "tool_free")'),
            ("judges/tool_augmented/src/experiments/tau_multiuser_voice/source_guard.py", 'profile("native", "tool_augmented", transport="audio")'),
            ("judges/ablations/src/experiments/tau_multiuser_voice/source_guard.py", 'profile("moss", "tool_free", arm="serial")'),
        ]
        neutral_re = re.compile(r"\b(" + "|".join(NEUTRAL_NAMES) + r")\b")
        for sg_path, prof_expr in sg_profiles:
            code = (
                "from mubench.config import activate, profile; "
                f"activate({prof_expr}); "
                "from experiments.tau_multiuser_voice import source_guard; "
                "import os; "
                "assert os.path.abspath(source_guard.__file__).endswith(" + repr(sg_path) + "); "
                "print(source_guard.CHECK_RULE)"
            )
            res = subprocess.run(
                [sys.executable, "-c", code],
                cwd=str(ROOT),
                env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MUBENCH_ABLATION_ARM="serial"),
                capture_output=True,
                text=True,
                check=True,
            )
            rule_text = res.stdout
            self.assertEqual(
                neutral_re.findall(rule_text), [], f"Neutral name leaked in {sg_path}"
            )
            self.assertIn("Participant A", rule_text)
            self.assertIn("Participant B", rule_text)

        # 5. participant_context.table(case) across both copies
        pc_paths = [
            "judges/common/src/experiments/tau_multiuser_voice/participant_context.py",
            "judges/tool_augmented/src/experiments/tau_multiuser_voice/participant_context.py",
        ]
        for idx, pc_path in enumerate(pc_paths):
            mod = _load_module(f"pc_mod_{idx}", pc_path)
            tbl = mod.table(c_fc03)
            self.assertEqual(tbl["enrollment_order"], c_fc03.enrollment_order)
            by_uid = {row["user_id"]: row for row in tbl["participants"]}
            for u in c_fc03.users:
                self.assertEqual(
                    by_uid[u.user_id]["public_participant_id"],
                    c_fc03.public_participant_id(u.user_id),
                )
                self.assertEqual(by_uid[u.user_id]["display_name"], u.display_name)


if __name__ == "__main__":
    unittest.main()
