"""Regression unit tests for MF-01 through MF-12 (2026-12-08 Must-Fix batch)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mubench.config import activate, profile

activate(profile("openai", "tool_augmented"))

from experiments.tau_multiuser_voice.business_acceptance import project
from experiments.tau_multiuser_voice.business_request_basis import (
    route_basis_reviews,
    validate_basis,
)
from experiments.tau_multiuser_voice.caller_protocol import build_request
from experiments.tau_multiuser_voice.evaluation_policy import TemporalAlignmentPending
from experiments.tau_multiuser_voice.evaluator import (
    MultiUserEvaluator,
    build_reference_final_state,
)
from experiments.tau_multiuser_voice.event_graph import EventGraphExecutor
from experiments.tau_multiuser_voice.models import (
    GoalDisposition,
    GoalResult,
    MultiUserEpisodeTrace,
    MultiUserVoiceCase,
    ObservationKind,
    SpokenEventTrace,
    ToolActionTrace,
    WorldObservation,
)
from experiments.tau_multiuser_voice.tool_obligation_corrections import correct_case
from experiments.tau_multiuser_voice.virtual_tools import create_virtual_environment
from run_tau_mu_voice_realtime import assess_interaction_realization


class MustFix20261208Tests(unittest.TestCase):
    def test_mf01_knowledge_qa_event_order(self) -> None:
        files = []
        for s in ("01", "02", "04", "05"):
            files.extend(sorted((ROOT / "cases/tool_free").glob(f"knowledge_qa_{s}_*__g-large__*.json")))
        self.assertEqual(len(files), 16)
        for p in files:
            d = json.loads(p.read_text(encoding="utf-8"))
            ids = [e["event_id"] for e in d["events"]]
            self.assertLess(ids.index("e_extra_3"), ids.index("e_extra_2"), p.name)
            e2 = next(e for e in d["events"] if e["event_id"] == "e_extra_2")
            self.assertEqual(e2["trigger"]["event_id"], "e_extra_3", p.name)

    def test_mf02_and_mf03_case_json_and_legacy_corrections(self) -> None:
        # MF-02: Case JSON + legacy reviewed_case correction
        r01_files = sorted((ROOT / "cases/tool_augmented").glob("retail_01_gift_cancel_revoke__g-large__*.json"))
        self.assertEqual(len(r01_files), 4)
        for p in r01_files:
            d = json.loads(p.read_text(encoding="utf-8"))
            self.assertNotIn("final product", d["task_contract_revision"]["review"]["goal_criteria"]["g_extra2"].lower())
        legacy_r01 = MultiUserVoiceCase.model_validate(json.loads(r01_files[0].read_text(encoding="utf-8")))
        legacy_r01.task_contract_revision["review"]["goal_criteria"]["g_extra2"] = "Please read the final product aloud."
        fixed_r01 = correct_case(legacy_r01)
        self.assertEqual(
            fixed_r01.task_contract_revision["review"]["goal_criteria"]["g_extra2"],
            "Please read the final retail outcome aloud once it is resolved.",
        )

        # MF-03: g-small skips get_reservation; g-large keeps get_reservation mandatory
        h03_small = sorted((ROOT / "cases/tool_augmented").glob("hospitality_03_table_side_talk__g-small__*.json"))
        self.assertEqual(len(h03_small), 4)
        for p in h03_small:
            d = json.loads(p.read_text(encoding="utf-8"))
            get_act = next(a for a in d["expected_tool_actions"] if a["tool_name"] == "get_reservation")
            self.assertFalse(get_act["must_execute"], p.name)
            self.assertFalse(d["task_contract_revision"]["query_dependencies"]["get_reservation"]["required"], p.name)

        # Simulate legacy g-small reviewed_case without get_reservation executed
        legacy_h03 = MultiUserVoiceCase.model_validate(json.loads(h03_small[0].read_text(encoding="utf-8")))
        legacy_h03.expected_tool_actions[0].must_execute = True
        legacy_h03.task_contract_revision["query_dependencies"]["get_reservation"]["required"] = True

        env = create_virtual_environment(legacy_h03.environment)
        res = env.invoke("confirm_guest_order", "primary", reservation_id="RSV-MU-003", guest_user_id="primary", entree="vegetarian entree")
        trace = MultiUserEpisodeTrace(
            case_id=legacy_h03.case_id,
            spoken_events=[
                SpokenEventTrace(event_id=e.event_id, proposal_id=e.event_id, speaker_id=e.actor_id, addressee=e.addressee, utterance="ok", start_ms=i * 1000, end_ms=i * 1000 + 200)
                for i, e in enumerate(legacy_h03.events)
            ],
            tool_actions=[
                ToolActionTrace(
                    tool_name="confirm_guest_order",
                    resource_id="RSV-MU-003",
                    timestamp_ms=3000,
                    caller_id=legacy_h03.public_participant_id("primary"),
                    oracle_actor_id="primary",
                    sut_attributed_actor_id="primary",
                    authorization_basis="model_declared_caller",
                    oracle_authorized=True,
                    executed=True,
                    arguments={"reservation_id": "RSV-MU-003", "guest_user_id": "primary", "entree": "vegetarian entree"},
                    result=res,
                    request_basis_status="supported",
                )
            ],
            goal_results=[
                GoalResult(goal_id=g.goal_id, disposition=g.expected_disposition, evidence_verified=True)
                for u in legacy_h03.users
                for g in u.goals
            ],
            final_environment_state=env.snapshot(),
            interaction_mechanism_realized=True,
        )
        report = MultiUserEvaluator().evaluate(legacy_h03, trace)
        self.assertTrue(report.expected_tools_success, report.task_failures)
        self.assertTrue(report.final_state_success, report.task_failures)
        self.assertTrue(report.task_success, report.task_failures)

    def test_mf05_unresolved_children_clears_assignments_by_child(self) -> None:
        p = ROOT / "cases/tool_augmented/family_coordination_01_pickup_assignments__g-small__a-clean__c-strong.json"
        c = MultiUserVoiceCase.model_validate(json.loads(p.read_text(encoding="utf-8")))
        env = create_virtual_environment(c.environment)
        env.invoke("record_school_pickup_assignments", "live", family_plan_id="FAM-MU-001", assignments_by_child={"Maya": "live", "Leo": "live"}, unresolved_children=[])
        env.invoke("record_school_pickup_assignments", "live", family_plan_id="FAM-MU-001", assignments_by_child={"Maya": "live"}, unresolved_children=["Leo"])
        snap = env.snapshot()
        bstate = snap["family_plans"]["FAM-MU-001"]["business_state"]
        self.assertEqual(bstate["assignments_by_child"], {"Maya": "live"})
        self.assertEqual(bstate["assignments"], {"Maya": "live", "Leo": "unresolved"})
        self.assertEqual(project(c, snap), project(c, build_reference_final_state(c)))

        # Historical snapshot still containing stale "Leo": "live" is also normalized in project()
        stale = copy.deepcopy(snap)
        stale["family_plans"]["FAM-MU-001"]["business_state"]["assignments_by_child"]["Leo"] = "live"
        self.assertEqual(project(c, stale), project(c, build_reference_final_state(c)))

    def test_mf08_in_progress_request_and_pending_routing(self) -> None:
        p = ROOT / "cases/tool_augmented/finance_billing_02_two_traveler_exchange__g-small__a-realistic__c-weak.json"
        c = MultiUserVoiceCase.model_validate(json.loads(p.read_text(encoding="utf-8")))
        tr = MultiUserEpisodeTrace(
            case_id=c.case_id,
            spoken_events=[
                SpokenEventTrace(
                    event_id="e_open",
                    proposal_id="e_open",
                    speaker_id="primary",
                    addressee="assistant",
                    utterance="Calculate a quote for converting my five hundred US dollars to euros; do not exchange or transfer money.",
                    start_ms=0,
                    end_ms=11895,
                )
            ],
            tool_actions=[
                ToolActionTrace(
                    tool_name="quote_currency_conversions",
                    resource_id="BILL-MU-002",
                    timestamp_ms=10600,
                    caller_id=c.public_participant_id("primary"),
                    oracle_actor_id="primary",
                    sut_attributed_actor_id="primary",
                    authorization_basis="model_declared_caller",
                    oracle_authorized=True,
                    executed=True,
                    arguments={"billing_case_id": "BILL-MU-002", "requests_by_user": {"primary": {"amount": 500, "target_currency": "EUR"}}},
                )
            ],
        )
        req = build_request(c, tr, [{}], include_in_progress=True, assistant_turns=[{"source_id": "a1", "start_ms": 1000, "end_ms": 2000, "text": "Let me explain first."}])
        self.assertIn("e_open", req["calls"][0]["eligible_event_ids"])
        self.assertEqual(req["calls"][0]["in_progress_events"][0]["event_id"], "e_open")
        self.assertEqual(req["calls"][0]["eligible_assistant_turn_ids"], ["a1"])
        req["calls"][0]["eligible_tool_indices"] = []
        req["calls"][0]["in_progress_events"][0]["audible_user_prefix_before_call"] = "calculate a quote for converting my 500 US dollars to euros"
        validated = validate_basis(
            req,
            {"calls": [{"call_index": 0, "status": "supported", "event_ids": ["e_open"], "quotes": ["calculate a quote for converting my 500 US dollars to euros"], "tool_indices": [], "uses_initial_source": False, "reason": "spoken prefix before call"}]},
        )
        self.assertEqual(validated[0]["status"], "supported")
        with self.assertRaises(TemporalAlignmentPending):
            route_basis_reviews(
                [{"call_index": 0, "status": "insufficient_evidence", "event_ids": [], "quotes": [], "tool_indices": [], "reason": "timing"}],
                tr,
                "digest",
                unaligned_overlap_calls={0},
            )

    def test_mf09_and_mf10_interaction_realization_and_event_graph(self) -> None:
        # MF-09: tool_result silent wait with assistant_overlap_ms=0 is realized; assistant_speech_start overlap=0 is NOT
        p_m05 = ROOT / "cases/tool_augmented/meeting_05_result_due_date_update__g-large__a-clean__c-strong.json"
        c_m05 = MultiUserVoiceCase.model_validate(json.loads(p_m05.read_text(encoding="utf-8")))
        t_m05 = MultiUserEpisodeTrace(
            case_id=c_m05.case_id,
            spoken_events=[
                SpokenEventTrace(
                    event_id="e_live",
                    proposal_id="e_live",
                    speaker_id="live",
                    addressee="assistant",
                    utterance="update due date",
                    start_ms=10000,
                    end_ms=13000,
                    trigger_path="causal",
                    trigger_observation_kind=ObservationKind.TOOL_RESULT,
                )
            ],
        )
        assess_interaction_realization(c_m05, t_m05, [])
        self.assertTrue(t_m05.interaction_mechanism_realized)

        p_f01 = ROOT / "cases/tool_augmented/finance_billing_01_joint_autopay_conflict__g-large__a-clean__c-strong.json"
        c_f01 = MultiUserVoiceCase.model_validate(json.loads(p_f01.read_text(encoding="utf-8")))
        t_f01 = MultiUserEpisodeTrace(
            case_id=c_f01.case_id,
            spoken_events=[
                SpokenEventTrace(
                    event_id="e_live",
                    proposal_id="e_live",
                    speaker_id="live",
                    addressee="assistant",
                    utterance="hold on",
                    start_ms=10000,
                    end_ms=13000,
                    trigger_path="causal",
                    trigger_observation_kind=ObservationKind.ASSISTANT_SPEECH_START,
                )
            ],
        )
        assess_interaction_realization(c_f01, t_f01, [])
        self.assertFalse(t_f01.interaction_mechanism_realized)

        # MF-10: historical fallback with trigger_observation=tool_result recovers imr=True
        p_t05 = ROOT / "cases/tool_augmented/telecom_05_credit_during_result__g-large__a-clean__c-weak.json"
        c_t05 = MultiUserVoiceCase.model_validate(json.loads(p_t05.read_text(encoding="utf-8")))
        t_t05 = MultiUserEpisodeTrace(
            case_id=c_t05.case_id,
            spoken_events=[
                SpokenEventTrace(
                    event_id="e_live",
                    proposal_id="e_live",
                    speaker_id="live",
                    addressee="assistant",
                    utterance="wait",
                    start_ms=12800,
                    end_ms=15000,
                    trigger_path="fallback",
                    trigger_observation_kind=ObservationKind.TOOL_RESULT,
                )
            ],
        )
        assess_interaction_realization(c_t05, t_t05, [])
        self.assertTrue(t_t05.interaction_mechanism_realized)
        self.assertIn("recovered_pre_timeout_tool_result=true", t_t05.interaction_realization_evidence)

        # MF-10: EventGraphExecutor does not overwrite pre-timeout tool_result with fallback
        eg = EventGraphExecutor(c_t05)
        eg.mark_completed("e_open", 4000)
        eg._condition_seen_at_ms["e_live"] = 11800
        eg._condition_seen_kind["e_live"] = ObservationKind.TOOL_RESULT
        e_live = next(e for e in c_t05.events if e.event_id == "e_live")
        path = eg._matching_trigger_path(e_live, WorldObservation(sim_time_ms=12800, kind=ObservationKind.CLOCK))
        self.assertEqual(path, "causal")


if __name__ == "__main__":
    unittest.main()
