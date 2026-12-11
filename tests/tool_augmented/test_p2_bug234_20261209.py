"""Regression unit tests for P2 eligible denominator + Bug 2/3/4 fixes (2026-12-09)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mubench.config import activate, profile

activate(profile("openai", "tool_augmented"))

from experiments.mu_bench.logical_time.online_users import OrderedOnlineEventGraph
from experiments.mu_bench.logical_time.pacing import build_case_pacing
from experiments.tau_multiuser_voice.models import (
    MultiUserEpisodeTrace,
    MultiUserVoiceCase,
    ObservationKind,
    SpokenEventTrace,
    WorldObservation,
)
from run_tau_mu_voice_realtime import assess_interaction_realization as assess_ta


class P2AndBug234Tests(unittest.TestCase):
    def test_bug2_meeting05_accepts_direct_update_or_lookup(self) -> None:
        files = sorted((ROOT / "cases/tool_augmented").glob("meeting_05_result_due_date_update__*.json"))
        self.assertEqual(len(files), 8)
        for p in files:
            c = MultiUserVoiceCase.model_validate(json.loads(p.read_text(encoding="utf-8")))
            e_live = next(e for e in c.events if e.event_id == "e_live")
            self.assertEqual(e_live.trigger.kind.value, "tool_result")
            self.assertEqual(e_live.trigger.tool_name, "update_task_due_date")
            ser = c.task_contract_revision["semantic_event_release"]["e_live"]
            self.assertEqual(ser["timeout_ms"], 20000)
            self.assertIn("update_task_due_date", ser["tool_result_names"])
            self.assertIn("get_meeting_record", ser["tool_result_names"])
            # Direct update_task_due_date releases e_live causally
            for tool_name in ("update_task_due_date", "get_meeting_record"):
                g = OrderedOnlineEventGraph(c, pacing_plan=build_case_pacing(c))
                g.mark_completed("e_open", 3000)
                g.pacing.observe_media(12000, False, False, played_duration_ms=0)
                ready = g.ready_events(
                    WorldObservation(
                        sim_time_ms=12000,
                        kind=ObservationKind.TOOL_RESULT,
                        tool_name=tool_name,
                        tool_result=json.dumps({"status": "ok"}),
                    )
                )
                self.assertEqual([e.event_id for e in ready], ["e_live"])
                self.assertEqual(g.pacing_audit[-1]["trigger_path"], "causal")
                self.assertEqual(g.pacing_audit[-1]["reason"], "actual_business_result")

    def test_bug3_tool_result_beats_deadline_and_timeout_is_20s(self) -> None:
        files = sorted((ROOT / "cases/tool_augmented").glob("*.json"))
        self.assertEqual(len(files), 408)
        for p in files:
            d = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(
                d["task_contract_revision"]["semantic_event_release"]["e_live"]["timeout_ms"],
                20000,
                p.name,
            )
        p_v03 = ROOT / "cases/tool_augmented/vehicle_03_warning_provenance__g-large__a-realistic__c-weak.json"
        c = MultiUserVoiceCase.model_validate(json.loads(p_v03.read_text(encoding="utf-8")))
        g = OrderedOnlineEventGraph(c, pacing_plan=build_case_pacing(c))
        g.mark_completed("e_open", 2831)
        # At t=11000 (previously > 2831+8000!), tool_result arrives and MUST be causal
        g.pacing.observe_media(11000, False, False, played_duration_ms=0)
        ready = g.ready_events(
            WorldObservation(
                sim_time_ms=11000,
                kind=ObservationKind.TOOL_RESULT,
                tool_name="get_active_route_eta",
                tool_result=json.dumps({"trip_id": "TRIP-MU-003", "result": {"eta_minutes": 42}}),
            )
        )
        self.assertEqual([e.event_id for e in ready], ["e_live"])
        self.assertEqual(g.pacing_audit[-1]["trigger_path"], "causal")
        self.assertEqual(g.pacing_audit[-1]["reason"], "actual_business_result")
        # Even at the exact deadline tick (2831 + 20000 = 22831), tool_ready wins over deadline_ready
        g2 = OrderedOnlineEventGraph(c, pacing_plan=build_case_pacing(c))
        g2.mark_completed("e_open", 2831)
        g2.pacing.observe_media(22831, False, False, played_duration_ms=0)
        ready2 = g2.ready_events(
            WorldObservation(
                sim_time_ms=22831,
                kind=ObservationKind.TOOL_RESULT,
                tool_name="get_active_route_eta",
                tool_result=json.dumps({"trip_id": "TRIP-MU-003", "result": {"eta_minutes": 42}}),
            )
        )
        self.assertEqual([e.event_id for e in ready2], ["e_live"])
        self.assertEqual(g2.pacing_audit[-1]["trigger_path"], "causal")
        self.assertEqual(g2.pacing_audit[-1]["reason"], "actual_business_result")

    def test_bug4_and_p2_short_reply_and_silence_config(self) -> None:
        for rel in (
            "runtime/runners/tool_free/run_mu_logical_voice.py",
            "runtime/runners/tool_augmented_audio/run_mu_logical_voice.py",
            "runtime/runners/ablations/run_audio_ablation.py",
        ):
            txt = (ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("post_assistant_user_silence_ms=(35_000", txt, rel)
            self.assertIn("p2-icb-ov0-20261209", txt, rel)
            self.assertIn("bounded_closure_budget_completion", txt, rel)
            self.assertIn("causal_zero_overlap_completion", txt, rel)
        p_f01 = ROOT / "cases/tool_augmented/finance_billing_01_joint_autopay_conflict__g-large__a-clean__c-strong.json"
        c = MultiUserVoiceCase.model_validate(json.loads(p_f01.read_text(encoding="utf-8")))
        t = MultiUserEpisodeTrace(
            case_id=c.case_id,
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
        # Without pacing_audit -> False (MF-09 preserved)
        assess_ta(c, t, [])
        self.assertFalse(t.interaction_mechanism_realized)
        # With short_reply_settled_after_causal_onset -> True (Bug 4b fixed)
        assess_ta(
            c,
            t,
            [],
            pacing_audit=[
                {
                    "event_id": "e_live",
                    "allow": True,
                    "reason": "short_reply_settled_after_causal_onset",
                }
            ],
        )
        self.assertTrue(t.interaction_mechanism_realized)
        self.assertIn("short_reply_settled_realized=true", t.interaction_realization_evidence)


if __name__ == "__main__":
    unittest.main()
