"""Issue #1 Phase 1 Triple-Permutation regression tests (SPEC Section 6.1)."""
from __future__ import annotations

from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mubench.config import activate, profile


_BASELINE_ENV = os.environ.get("MUBENCH_BASELINE_REPO", "").strip()
BASELINE_REPO = Path(_BASELINE_ENV) if _BASELINE_ENV else (ROOT / "__no_external_baseline__")
ALL_CASES_CACHE: dict[str, dict] | None = None


def _load_all_cases() -> dict[str, dict]:
    global ALL_CASES_CACHE
    if ALL_CASES_CACHE is not None:
        return ALL_CASES_CACHE
    cases: dict[str, dict] = {}
    for subset in ("tool_free", "tool_augmented"):
        for p in sorted((ROOT / "cases" / subset).glob("*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            cases[d["case_id"]] = d
    ALL_CASES_CACHE = cases
    return cases


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class FakeTTS:
    sample_rate = 16000

    def synthesize(self, text: str, voice_id: str) -> bytes:
        return b"\x01\x00" * 1600


class TestIssue1Permutations(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._saved_sys_path = list(sys.path)
        cls._saved_environ = dict(os.environ)
        cls._saved_modules = set(sys.modules.keys())
        activate(profile("chat", "tool_free"))
        from experiments.tau_multiuser_voice.enrollment import InSessionVoiceEnrollment
        from experiments.tau_multiuser_voice.models import MultiUserVoiceCase
        from experiments.tau_multiuser_voice.permutation import (
            NEUTRAL_NAMES,
            PERMUTATION_VERSION,
            compute_triple_permutation,
            permute_case_dict,
        )
        from experiments.tau_multiuser_voice.tts_backends import CosyVoiceTTS
        from experiments.tau_multiuser_voice.tts_http import (
            RemoteCosyVoiceTTS,
            TTSCaseRegistration,
            TTSProfile,
        )
        from experiments.tau_multiuser_voice.voice_bank import (
            ManifestVoiceBankTTS,
            write_manifest_template,
        )
        import ablation_core
        from services.tts.server import CosyVoiceServiceRuntime

        g = globals()
        g.update({
            "InSessionVoiceEnrollment": InSessionVoiceEnrollment,
            "MultiUserVoiceCase": MultiUserVoiceCase,
            "NEUTRAL_NAMES": NEUTRAL_NAMES,
            "PERMUTATION_VERSION": PERMUTATION_VERSION,
            "compute_triple_permutation": compute_triple_permutation,
            "permute_case_dict": permute_case_dict,
            "CosyVoiceTTS": CosyVoiceTTS,
            "RemoteCosyVoiceTTS": RemoteCosyVoiceTTS,
            "TTSCaseRegistration": TTSCaseRegistration,
            "TTSProfile": TTSProfile,
            "ManifestVoiceBankTTS": ManifestVoiceBankTTS,
            "write_manifest_template": write_manifest_template,
            "ablation_core": ablation_core,
            "CosyVoiceServiceRuntime": CosyVoiceServiceRuntime,
        })

    @classmethod
    def tearDownClass(cls) -> None:
        sys.path[:] = cls._saved_sys_path
        os.environ.clear()
        os.environ.update(cls._saved_environ)

    def test_01_isolation_and_direct_url(self) -> None:
        import mubench

        resolved = Path(mubench.__file__).resolve()
        self.assertTrue(
            resolved.is_relative_to(ROOT),
            f"mubench.__file__ resolved outside target repo: {resolved}",
        )
        site_pkgs = ROOT / "env/python/runner/lib/python3.10/site-packages"
        if site_pkgs.exists():
            direct_urls = list(site_pkgs.glob("mubench-*.dist-info/direct_url.json"))
            self.assertTrue(direct_urls, "missing editable direct_url.json in runner venv")
            info = json.loads(direct_urls[0].read_text(encoding="utf-8"))
            self.assertEqual(info.get("url"), f"file://{ROOT}")
            self.assertTrue(info.get("dir_info", {}).get("editable"))

    def test_02_determinism_and_pythonhashseed_independence(self) -> None:
        sample_id = "airline_04_gate_announcement_collision__g-large__a-clean__c-strong"
        raw_case = _load_all_cases()[sample_id]
        stripped = json.loads(json.dumps(raw_case))
        stripped.pop("public_participant_ids", None)
        stripped.pop("enrollment_order", None)
        stripped.get("task_contract_revision", {}).pop("identity_permutation", None)

        p1 = compute_triple_permutation(stripped)
        p2 = compute_triple_permutation(stripped)
        self.assertEqual(p1, p2)
        permuted_a = permute_case_dict(stripped)
        permuted_b = permute_case_dict(stripped)
        self.assertEqual(permuted_a, permuted_b)

        outputs = []
        for seed in ("0", "1", "42"):
            env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONDONTWRITEBYTECODE="1")
            code = (
                "import json; "
                "from pathlib import Path; "
                "from mubench.config import activate, profile; "
                "activate(profile(\"chat\", \"tool_free\")); "
                "from experiments.tau_multiuser_voice.permutation import permute_case_dict; "
                f"d = json.loads(Path({str(ROOT / 'cases/tool_free' / f'{sample_id}.json')!r}).read_text()); "
                "d2 = permute_case_dict(json.loads(json.dumps(d))); "
                "print(json.dumps({'pub': d2['public_participant_ids'], 'enroll': d2['enrollment_order'], 'names': d2['task_contract_revision']['identity_permutation']}, sort_keys=True))"
            )
            res = subprocess.run(
                [sys.executable, "-c", code],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            outputs.append(res.stdout.strip())
        self.assertEqual(len(set(outputs)), 1, f"PYTHONHASHSEED variance: {outputs}")

        if BASELINE_REPO.exists():
            raw_outputs = []
            for seed in ("0", "1", "42"):
                env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONDONTWRITEBYTECODE="1")
                code = (
                    "import json; "
                    "from pathlib import Path; "
                    "from mubench.config import activate, profile; "
                    "activate(profile(\"chat\", \"tool_free\")); "
                    "from experiments.tau_multiuser_voice.permutation import permute_case_dict; "
                    f"d = json.loads(Path({str(BASELINE_REPO / 'cases/tool_free' / f'{sample_id}.json')!r}).read_text()); "
                    "d2 = permute_case_dict(d); "
                    "print(json.dumps(d2, sort_keys=True))"
                )
                res = subprocess.run(
                    [sys.executable, "-c", code],
                    cwd=str(ROOT),
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                raw_outputs.append(res.stdout.strip())
            self.assertEqual(len(set(raw_outputs)), 1)
            self.assertEqual(json.loads(raw_outputs[0]), raw_case)

    def test_03_800_case_triple_deshortcutting_and_mutual_independence(self) -> None:
        cases = _load_all_cases()
        self.assertEqual(len(cases), 800)

        primary_p01 = 0
        live_p02 = 0
        primary_avery = 0
        live_blake = 0
        enroll_1_2 = 0
        enroll_eq_users = 0
        enroll_eq_pub = 0
        joint_pub_enroll = 0
        joint_pub_name = 0
        joint_enroll_name = 0
        full_joint = 0

        for cid, d in cases.items():
            pub = d["public_participant_ids"]
            enroll = d["enrollment_order"]
            users = d["users"]
            user_ids = [u["user_id"] for u in users]
            names = {u["user_id"]: u["display_name"] for u in users}

            self.assertEqual(set(pub.keys()), set(user_ids), cid)
            self.assertEqual(
                set(pub.values()), {f"p{i:02d}" for i in range(1, len(users) + 1)}, cid
            )
            self.assertEqual(len(enroll), len(set(enroll)), cid)
            self.assertEqual(set(enroll), set(user_ids), cid)

            is_pub = pub["primary"] == "p01" and pub["live"] == "p02"
            is_enr = enroll.index("primary") == 0 and enroll.index("live") == 1
            is_nam = names["primary"] == "Avery" and names["live"] == "Blake"

            if pub["primary"] == "p01":
                primary_p01 += 1
            if pub["live"] == "p02":
                live_p02 += 1
            if names["primary"] == "Avery":
                primary_avery += 1
            if names["live"] == "Blake":
                live_blake += 1
            if is_enr:
                enroll_1_2 += 1
            if enroll == user_ids:
                enroll_eq_users += 1
            if enroll == sorted(user_ids, key=lambda uid: pub[uid]):
                enroll_eq_pub += 1

            if is_pub and is_enr:
                joint_pub_enroll += 1
            if is_pub and is_nam:
                joint_pub_name += 1
            if is_enr and is_nam:
                joint_enroll_name += 1
            if is_pub and is_enr and is_nam:
                full_joint += 1

        n = len(cases)
        self.assertLess(primary_p01 / n, 0.50)
        self.assertLess(live_p02 / n, 0.50)
        self.assertLess(primary_avery / n, 0.50)
        self.assertLess(live_blake / n, 0.50)
        self.assertLess(enroll_1_2 / n, 0.50)
        self.assertLess(enroll_eq_users / n, 0.50)
        self.assertLess(enroll_eq_pub / n, 0.50)
        self.assertLess(full_joint / n, 0.05)
        self.assertLess(joint_pub_enroll / n, 0.15)
        self.assertLess(joint_pub_name / n, 0.15)
        self.assertLess(joint_enroll_name / n, 0.15)

    def test_04_nova_preamble_and_activation_across_enrollment_modes(self) -> None:
        target_id = next(
            cid
            for cid, d in _load_all_cases().items()
            if cid.startswith("airline_04_gate_announcement_collision__g-large__")
            and d["enrollment_order"][0] != "primary"
            and d["public_participant_ids"]["primary"] != "p01"
        )
        case = MultiUserVoiceCase.model_validate(_load_all_cases()[target_id])
        preamble_prefix = "You are Nova, our assistant. We will now introduce the users one by one."

        # 1a. InSessionVoiceEnrollment with separate_session_protocol=True
        with patch(
            "experiments.tau_multiuser_voice.scene_audio.render_source",
            return_value=(b"\x01\x00" * 1600, {"voice": "narrator"}),
        ):
            en_sep = InSessionVoiceEnrollment(
                case=case, tts=FakeTTS(), separate_session_protocol=True
            )
        self.assertIsNotNone(en_sep.session_protocol_audio)
        self.assertIn(preamble_prefix, en_sep.session_protocol_audio["utterance"])
        self.assertEqual([t.user_id for t in en_sep.traces], case.enrollment_order)
        for tr in en_sep.traces:
            self.assertNotIn(preamble_prefix, tr.utterance)
        self.assertIsNotNone(en_sep.activation_trace)
        self.assertEqual(en_sep.activation_trace.caller_user_id, case.assistant_activation.caller_user_id)
        fallback_case = case.model_copy(deep=True)
        fallback_case.assistant_activation.caller_user_id = None
        en_fb = InSessionVoiceEnrollment(case=fallback_case, tts=FakeTTS(), separate_session_protocol=False)
        self.assertEqual(en_fb.activation_trace.caller_user_id, case.enrollment_order[0])

        # 1b. InSessionVoiceEnrollment with separate_session_protocol=False
        en_inline = InSessionVoiceEnrollment(
            case=case, tts=FakeTTS(), separate_session_protocol=False
        )
        self.assertIsNone(en_inline.session_protocol_audio)
        self.assertEqual([t.user_id for t in en_inline.traces], case.enrollment_order)
        self.assertIn(preamble_prefix, en_inline.traces[0].utterance)
        for tr in en_inline.traces[1:]:
            self.assertNotIn(preamble_prefix, tr.utterance)

        # 1c. Explicit caller_user_id vs None, and enabled=False
        explicit_case = case.model_copy(deep=True)
        explicit_case.assistant_activation.caller_user_id = "extra2"
        en_explicit = InSessionVoiceEnrollment(
            case=explicit_case, tts=FakeTTS(), separate_session_protocol=False
        )
        self.assertEqual(en_explicit.activation_trace.caller_user_id, "extra2")

        disabled_case = case.model_copy(deep=True)
        disabled_case.assistant_activation.enabled = False
        en_disabled = InSessionVoiceEnrollment(
            case=disabled_case, tts=FakeTTS(), separate_session_protocol=False
        )
        self.assertIsNone(en_disabled.activation_trace)
        for q in en_disabled.queues.values():
            self.assertTrue(all(item.audio_id != "assistant-activation" for item in q.items))

        # 2. voice_bank.py: write_manifest_template, validate_for_case, validate_for_plan, mode="none"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tpl_path = tmp_dir / "manifest_tpl.json"
            bank_case = case.model_copy(deep=True)
            bank_case.assistant_activation.caller_user_id = None
            for idx, ev in enumerate(bank_case.events):
                if not ev.fixed_utterance:
                    ev.fixed_utterance = f"Fixed line {idx} for {ev.event_id}."
                ev.fixed_utterance_exact = True
            write_manifest_template(bank_case, tpl_path, track="clean_synthetic")
            tpl = json.loads(tpl_path.read_text(encoding="utf-8"))
            spk_by_uid = {s["user_id"]: s for s in tpl["speakers"]}
            enroll_by_uid = {
                uid: [c for c in spk_by_uid[uid]["clips"] if c["phase"] == "enrollment"]
                for uid in bank_case.enrollment_order
            }
            first_uid = bank_case.enrollment_order[0]
            self.assertIn(preamble_prefix, enroll_by_uid[first_uid][0]["text"])
            for uid in bank_case.enrollment_order[1:]:
                self.assertNotIn(preamble_prefix, enroll_by_uid[uid][0]["text"])
            act_clips = [
                (s["user_id"], c)
                for s in tpl["speakers"]
                for c in s["clips"]
                if c["phase"] == "activation"
            ]
            self.assertEqual(len(act_clips), 1)
            self.assertEqual(act_clips[0][0], first_uid)

            import wave
            wav_path = tmp_dir / "dummy.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x01\x00" * 1600)
            wav_sha = hashlib.sha256(wav_path.read_bytes()).hexdigest()

            def _hydrate_manifest(raw_tpl: dict) -> dict:
                m = json.loads(json.dumps(raw_tpl))
                m["voice_bank_version"] = "1.0"
                for spk in m["speakers"]:
                    spk["backend"] = "cosyvoice"
                    spk["model_id"] = "cosyvoice"
                    spk["model_version"] = "v1"
                    spk["license_id"] = "CC0-1.0"
                    for clip in spk["clips"]:
                        clip["wav_path"] = "dummy.wav"
                        clip["sha256"] = wav_sha
                return m

            manifest_path = tmp_dir / "manifest.json"
            manifest_path.write_text(
                json.dumps(_hydrate_manifest(tpl), indent=2), encoding="utf-8"
            )
            bank = ManifestVoiceBankTTS(manifest_path, require_complete_quality=False)
            bank.validate_for_case(bank_case)
            plan = SimpleNamespace(case_id=bank_case.case_id, complete=True, events=[SimpleNamespace(actor_id=ev.actor_id, utterance=ev.fixed_utterance) for ev in bank_case.events])
            bank.validate_for_plan(bank_case, plan)

            # mode="none" in write_manifest_template & validate_for_case
            none_case = bank_case.model_copy(deep=True)
            none_case.voice_enrollment.mode = "none"
            none_tpl_path = tmp_dir / "none_tpl.json"
            write_manifest_template(none_case, none_tpl_path, track="clean_synthetic")
            none_tpl = json.loads(none_tpl_path.read_text(encoding="utf-8"))
            self.assertEqual(
                [c for s in none_tpl["speakers"] for c in s["clips"] if c["phase"] == "enrollment"],
                [],
            )
            none_act = [
                (s["user_id"], c)
                for s in none_tpl["speakers"]
                for c in s["clips"]
                if c["phase"] == "activation"
            ]
            self.assertEqual(len(none_act), 1)
            self.assertEqual(none_act[0][0], none_case.users[0].user_id)

            none_mpath = tmp_dir / "none_manifest.json"
            none_mpath.write_text(
                json.dumps(_hydrate_manifest(none_tpl), indent=2), encoding="utf-8"
            )
            none_bank = ManifestVoiceBankTTS(none_mpath, require_complete_quality=False)
            none_bank.validate_for_case(none_case)
            none_bank.validate_for_plan(none_case, plan)

    def test_05_run_text_case_preamble_activation_and_receipts(self) -> None:
        ta_id = next(
            cid
            for cid, d in _load_all_cases().items()
            if cid.startswith("meeting_02_assignee_correction__g-large__")
            and d["enrollment_order"][0] != "primary"
        )
        code = f"""
import json, os, tempfile
from pathlib import Path
from mubench.config import activate, profile
activate(profile("chat", "tool_augmented", transport="text"))
from run_text_case import Episode

raw = json.loads(Path({str(ROOT / "cases/tool_augmented" / f"{ta_id}.json")!r}).read_text())
with tempfile.TemporaryDirectory() as tmp:
    t = Path(tmp)
    cdir = t / "cases"
    cdir.mkdir()
    (cdir / f"{{raw['case_id']}}.json").write_text(json.dumps(raw))
    cfg = t / "cfg.json"
    cfg.write_text(json.dumps({{"model": "stub", "api_key": "stub", "base_url": "http://127.0.0.1:1/v1"}}))
    os.environ["MUBENCH_CASE_DIR"] = str(cdir)
    os.environ["MUBENCH_CONFIG_FILE"] = str(cfg)
    ep = Episode(raw["case_id"], str(t / "out_default"))
    reg = json.loads((t / "out_default/registration_text.json").read_text())
    ve = json.loads((t / "out_default/voice_enrollment.before_judge.json").read_text())
    assert [x["user_id"] for x in reg["intros"]] == raw["enrollment_order"]
    preamble = "You are Nova, our assistant. We will now introduce the users one by one."
    assert preamble in reg["intros"][0]["voice_sample_text"]
    assert all(preamble not in x["voice_sample_text"] for x in reg["intros"][1:])
    assert ep.trace.assistant_activation.caller_user_id == raw["assistant_activation"]["caller_user_id"]
    raw_fb = json.loads(json.dumps(raw))
    raw_fb["assistant_activation"]["caller_user_id"] = None
    (cdir / f"{{raw['case_id']}}.json").write_text(json.dumps(raw_fb))
    ep_fb = Episode(raw["case_id"], str(t / "out_fallback"))
    assert ep_fb.trace.assistant_activation.caller_user_id == raw["enrollment_order"][0]
    assert reg["identity_permutation"] == raw["task_contract_revision"]["identity_permutation"]
    assert ve["enrollment_order"] == raw["enrollment_order"]
    assert ep.trace.identity_permutation == raw["task_contract_revision"]["identity_permutation"]

    raw2 = json.loads(json.dumps(raw))
    raw2["assistant_activation"]["caller_user_id"] = "extra2"
    (cdir / f"{{raw['case_id']}}.json").write_text(json.dumps(raw2))
    ep2 = Episode(raw["case_id"], str(t / "out_explicit"))
    assert ep2.trace.assistant_activation.caller_user_id == "extra2"

    raw3 = json.loads(json.dumps(raw))
    raw3["assistant_activation"]["enabled"] = False
    (cdir / f"{{raw['case_id']}}.json").write_text(json.dumps(raw3))
    ep3 = Episode(raw["case_id"], str(t / "out_disabled"))
    assert ep3.trace.assistant_activation is None
    reg3 = json.loads((t / "out_disabled/registration_text.json").read_text())
    assert reg3["activation"] is None
    ve3 = json.loads((t / "out_disabled/voice_enrollment.before_judge.json").read_text())
    assert ve3["assistant_activation"] is None
print("OK")
"""
        res = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(ROOT),
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("OK", res.stdout)

    def test_06_tts_cache_key_differentiation(self) -> None:
        sample_id = "airline_04_gate_announcement_collision__g-small__a-clean__c-strong"
        case = MultiUserVoiceCase.model_validate(_load_all_cases()[sample_id])
        catalog_path = ROOT / "assets/voices/catalog/voice_catalog.json"
        bindings_path = ROOT / "assets/voices/bindings.json"
        fake_pcm = b"\x01\x00" * 1600
        utterance = "Nova, registration is complete."

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir_a = Path(tmp) / "with_manifest_a"
            cache_dir_b = Path(tmp) / "with_manifest_b"
            tts_a = CosyVoiceTTS(
                model_dir=Path(tmp) / "model",
                catalog_path=catalog_path,
                binding_manifest_path=bindings_path,
                case_id=case.case_id,
                assignment_seed=123,
                cache_dir=cache_dir_a,
            )
            tts_b = CosyVoiceTTS(
                model_dir=Path(tmp) / "model",
                catalog_path=catalog_path,
                binding_manifest_path=bindings_path,
                case_id=case.case_id,
                assignment_seed=123,
                cache_dir=cache_dir_b,
            )
            u0 = case.users[0]
            user_a = SimpleNamespace(
                user_id=u0.user_id,
                display_name="Blake",
                public_participant_id="p01",
                voice=u0.voice,
            )
            user_b = SimpleNamespace(
                user_id=u0.user_id,
                display_name="Devon",
                public_participant_id="p02",
                voice=u0.voice,
            )
            other_users = [
                SimpleNamespace(
                    user_id=u.user_id,
                    display_name=u.display_name,
                    public_participant_id=case.public_participant_id(u.user_id),
                    voice=u.voice,
                )
                for u in case.users[1:]
            ]
            with patch.object(
                CosyVoiceTTS,
                "_render",
                return_value=(fake_pcm, {"hard_valid": True, "duration_accepted": True}),
            ):
                tts_a.register_profiles([user_a, *other_users])
                tts_a.synthesize(utterance, u0.voice.voice_id)
                tts_b.register_profiles([user_b, *other_users])
                tts_b.synthesize(utterance, u0.voice.voice_id)

            keys_a = {p.stem for p in cache_dir_a.glob("*.pcm")}
            keys_b = {p.stem for p in cache_dir_b.glob("*.pcm")}
            self.assertEqual(len(keys_a), 1)
            self.assertEqual(len(keys_b), 1)
            self.assertNotEqual(keys_a, keys_b)

            cache_dir_c = Path(tmp) / "no_manifest_a"
            cache_dir_d = Path(tmp) / "no_manifest_b"
            tts_c = CosyVoiceTTS(
                model_dir=Path(tmp) / "model",
                catalog_path=catalog_path,
                binding_manifest_path=None,
                case_id=case.case_id,
                assignment_seed=123,
                cache_dir=cache_dir_c,
            )
            tts_d = CosyVoiceTTS(
                model_dir=Path(tmp) / "model",
                catalog_path=catalog_path,
                binding_manifest_path=None,
                case_id=case.case_id,
                assignment_seed=123,
                cache_dir=cache_dir_d,
            )
            with patch.object(
                CosyVoiceTTS,
                "_render",
                return_value=(fake_pcm, {"hard_valid": True, "duration_accepted": True}),
            ):
                tts_c.register_profiles([user_a, *other_users])
                tts_c.synthesize(utterance, u0.voice.voice_id)
                tts_d.register_profiles([user_b, *other_users])
                tts_d.synthesize(utterance, u0.voice.voice_id)
            keys_c = {p.stem for p in cache_dir_c.glob("*.pcm")}
            keys_d = {p.stem for p in cache_dir_d.glob("*.pcm")}
            self.assertNotEqual(keys_c, keys_d)

        p1 = RemoteCosyVoiceTTS._profile_payload(user_a)
        p2 = RemoteCosyVoiceTTS._profile_payload(user_b)
        p3 = RemoteCosyVoiceTTS._profile_payload(
            SimpleNamespace(
                user_id="live",
                display_name="Blake",
                public_participant_id="p01",
                voice=u0.voice,
            )
        )
        self.assertIsInstance(p1, TTSProfile)
        self.assertEqual(p1.display_name, "Blake")
        self.assertEqual(p1.public_participant_id, "p01")
        reg1 = TTSCaseRegistration(run_namespace="r1", case_id=case.case_id, assignment_seed=123, profiles=[p1])
        reg2 = TTSCaseRegistration(run_namespace="r1", case_id=case.case_id, assignment_seed=123, profiles=[p2])
        reg3 = TTSCaseRegistration(run_namespace="r1", case_id=case.case_id, assignment_seed=123, profiles=[p3])
        self.assertNotEqual(reg1.profile_digest(), reg2.profile_digest())
        self.assertNotEqual(reg1.profile_digest(), reg3.profile_digest())
        srv_user = CosyVoiceServiceRuntime._user(p2)
        self.assertEqual(srv_user.display_name, "Devon")
        self.assertEqual(srv_user.public_participant_id, "p02")

        rt_tf = _load_module(
            "tf_realtime_mod", ROOT / "judges/tool_free/run_tau_mu_voice_realtime.py"
        )
        GPTAudioTTS = rt_tf.GPTAudioTTS
        with tempfile.TemporaryDirectory() as tmp:
            g1 = GPTAudioTTS(bridge=None, url="http://stub", key="stub", model="gpt-4o-audio-preview", cache_dir=Path(tmp) / "g1")
            g2 = GPTAudioTTS(bridge=None, url="http://stub", key="stub", model="gpt-4o-audio-preview", cache_dir=Path(tmp) / "g2")
            g3 = GPTAudioTTS(bridge=None, url="http://stub", key="stub", model="gpt-4o-audio-preview", cache_dir=Path(tmp) / "g3")
            gk1, gk2, gk3 = set(), set(), set()
            g1._render_attempts = lambda **kw: (gk1.add(kw["cache_path"].stem), fake_pcm)[1]
            g2._render_attempts = lambda **kw: (gk2.add(kw["cache_path"].stem), fake_pcm)[1]
            g3._render_attempts = lambda **kw: (gk3.add(kw["cache_path"].stem), fake_pcm)[1]
            g1.register_profiles([user_a])
            g2.register_profiles([user_b])
            g3.register_profiles(
                [
                    SimpleNamespace(
                        user_id="live",
                        display_name="Blake",
                        public_participant_id="p01",
                        voice=u0.voice,
                    )
                ]
            )
            g1.synthesize(utterance, u0.voice.voice_id)
            g2.synthesize(utterance, u0.voice.voice_id)
            g3.synthesize(utterance, u0.voice.voice_id)
            self.assertEqual(len(gk1), 1)
            self.assertEqual(len(gk2), 1)
            self.assertEqual(len(gk3), 1)
            self.assertNotEqual(gk1, gk2)
            self.assertNotEqual(gk1, gk3)

    def test_07_800_case_name_id_consistency_and_third_party_preservation(self) -> None:
        cases = _load_all_cases()
        for cid, d in cases.items():
            tcr = d["task_contract_revision"]
            perm = tcr["identity_permutation"]
            self.assertEqual(perm["version"], PERMUTATION_VERSION, cid)
            name_map = perm["display_name_map"]
            self.assertEqual(set(name_map.keys()), set(NEUTRAL_NAMES), cid)
            self.assertEqual(set(name_map.values()), set(NEUTRAL_NAMES), cid)

            if cid.startswith("healthcare_care_02_medication_list_source__"):
                pk_text = "\n".join(d["users"][0]["private_knowledge"])
                expected_pub = d["public_participant_ids"]["primary"]
                self.assertIn(f"My public code is {expected_pub}.", pk_text, cid)

            if cid.startswith("housing_location_05_group_viewing_schedule__"):
                pub_ids = d["environment"]["initial_state"]["property_searches"][
                    "HOME-MU-005"
                ]["business_state"]["public_ids"]
                self.assertEqual(
                    pub_ids,
                    {
                        "primary": d["public_participant_ids"]["primary"],
                        "live": d["public_participant_ids"]["live"],
                    },
                    cid,
                )

            if cid.startswith("travel_identity_02_multi_traveler_documents__"):
                docs = d["environment"]["initial_state"]["traveler_documents"]
                self.assertIn("DOC-MU-002-P01", docs, cid)
                self.assertIn("DOC-MU-002-P02", docs, cid)
                self.assertEqual(
                    docs["DOC-MU-002-P01"]["owner_public_id"],
                    d["public_participant_ids"]["primary"],
                    cid,
                )
                self.assertEqual(
                    docs["DOC-MU-002-P02"]["owner_public_id"],
                    d["public_participant_ids"]["live"],
                    cid,
                )
                dir_rows = d["environment"]["initial_state"]["document_cases"][
                    "DOC-MU-002"
                ]["business_state"]["traveler_record_directory"]
                by_rec = {r["document_record_id"]: r for r in dir_rows}
                self.assertEqual(
                    by_rec["DOC-MU-002-P01"]["owner_public_id"],
                    d["public_participant_ids"]["primary"],
                )
                self.assertEqual(
                    by_rec["DOC-MU-002-P02"]["owner_public_id"],
                    d["public_participant_ids"]["live"],
                )

        if BASELINE_REPO.exists():
            import re

            tp_re = re.compile(r"\b(Maya|Leo|Taylor|Jordan)\b")
            for subset in ("tool_free", "tool_augmented"):
                for p in sorted((ROOT / "cases" / subset).glob("*.json")):
                    after_s = p.read_text(encoding="utf-8")
                    before_s = (BASELINE_REPO / "cases" / subset / p.name).read_text(
                        encoding="utf-8"
                    )
                    self.assertEqual(
                        Counter(tp_re.findall(after_s)),
                        Counter(tp_re.findall(before_s)),
                        p.name,
                    )

    def test_08_synchronized_models_and_ablation_routing(self) -> None:
        core_models = _load_module(
            "core_models_check",
            ROOT / "runtime/core/src/experiments/tau_multiuser_voice/models.py",
        )
        ta_models = _load_module(
            "ta_models_check",
            ROOT
            / "runtime/protocols/tool_augmented/src/experiments/tau_multiuser_voice/models.py",
        )
        sample_id = next(
            cid
            for cid, d in _load_all_cases().items()
            if cid.startswith("airline_04_gate_announcement_collision__g-large__")
            and d["enrollment_order"] != [u["user_id"] for u in d["users"]]
            and d["public_participant_ids"]["primary"] != "p01"
        )
        raw = _load_all_cases()[sample_id]
        for mod in (core_models, ta_models):
            m = mod.MultiUserVoiceCase.model_validate(raw)
            self.assertEqual(m.public_participant_id("primary"), raw["public_participant_ids"]["primary"])
            self.assertEqual([u.user_id for u in m.ordered_enrolled_users()], raw["enrollment_order"])
            self.assertEqual(m.identity_permutation_metadata()["public_id_map"], raw["public_participant_ids"])
            tr = mod.MultiUserEpisodeTrace(case_id=m.case_id, identity_permutation=m.identity_permutation_metadata())
            self.assertEqual(tr.identity_permutation["enrollment_order"], raw["enrollment_order"])

            bad = json.loads(json.dumps(raw))
            bad["public_participant_ids"]["primary"] = "p99"
            with self.assertRaises(ValueError):
                mod.MultiUserVoiceCase.model_validate(bad)

        self.assertIn("public_participant_ids", ablation_core.TASK_FIELDS)
        self.assertIn("enrollment_order", ablation_core.TASK_FIELDS)
        event0 = raw["events"][0]
        ev_payload = {"event_id": event0["event_id"], "speaker_id": event0["actor_id"], "addressee": event0.get("addressee"), "thread_id": event0.get("thread_id")}
        rp = ablation_core.routing_payload(raw, ev_payload)
        self.assertEqual(rp["speaker_id"], raw["public_participant_ids"][event0["actor_id"]])
        self.assertEqual(rp["requester_id"], raw["public_participant_ids"][event0["actor_id"]])

        with tempfile.TemporaryDirectory() as tmp:
            for arm in ("serial_identity", "serial_identity_semantics"):
                exp = ablation_core.Experiment(arm, raw, Path(tmp) / arm)
                self.assertEqual(
                    exp.manifest["task_contract_sha256"],
                    ablation_core.task_digest(raw),
                )
            exp_sem = ablation_core.Experiment(
                "serial_identity_semantics", raw, Path(tmp) / "sem_run"
            )
            prior_uid = raw["events"][0]["actor_id"]
            ev = SimpleNamespace(
                event_id=raw["events"][1]["event_id"],
                actor_id=raw["events"][1]["actor_id"],
                addressee=raw["events"][1]["addressee"],
                thread_id=raw["events"][1]["thread_id"],
            )
            proposal = SimpleNamespace(utterance="Check that flight now.")
            fake_session = SimpleNamespace(
                backend=None,
                contract_audit=[
                    {
                        "event_id": ev.event_id,
                        "accepted": True,
                        "context": {
                            "allowed_evidence": [
                                {
                                    "source": "played_public_speech",
                                    "speaker": prior_uid,
                                    "text": "Earlier turn.",
                                    "start_ms": 0,
                                    "end_ms": 500,
                                }
                            ]
                        },
                    }
                ],
            )
            captured_history = []

            def fake_compile(backend, utterance, routing, audit, history):
                captured_history.append((routing, history))
                audit.append({"forced_accept": False})
                return {"goal": {"value": "check", "evidence": utterance}, "operation": "request", "arguments": [], "constraints": []}

            with patch.object(ablation_core, "compile_semantics", side_effect=fake_compile):
                exp_sem.after_proposal(fake_session, ev, proposal)
            self.assertEqual(len(captured_history), 1)
            routing_out, hist_out = captured_history[0]
            self.assertEqual(routing_out["speaker_id"], raw["public_participant_ids"][ev.actor_id])
            self.assertEqual(hist_out[0]["speaker"], raw["public_participant_ids"][prior_uid])

    def test_09_r5_stage2_voice_bindings_and_no_oracle_leaks(self) -> None:
        if BASELINE_REPO.exists():
            for subset in ("tool_free", "tool_augmented"):
                for p in sorted((ROOT / "cases" / subset).glob("*.json")):
                    after = json.loads(p.read_text(encoding="utf-8"))
                    before = json.loads((BASELINE_REPO / "cases" / subset / p.name).read_text(encoding="utf-8"))
                    self.assertEqual(len(after["events"]), len(before["events"]), p.name)
                    for ea, eb in zip(after["events"], before["events"]):
                        for k in (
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
                        ):
                            self.assertEqual(ea.get(k), eb.get(k), (p.name, ea["event_id"], k))
                    for ua, ub in zip(after["users"], before["users"]):
                        self.assertEqual(ua["user_id"], ub["user_id"], p.name)
                        self.assertEqual(ua["voice"], ub["voice"], p.name)
                        self.assertEqual(ua["persona"], ub["persona"], p.name)

            b_after = json.loads((ROOT / "assets/voices/bindings.json").read_text(encoding="utf-8"))
            b_before = json.loads((BASELINE_REPO / "assets/voices/bindings.json").read_text(encoding="utf-8"))
            self.assertEqual(len(b_after["bindings"]), 3200)
            self.assertEqual(len(b_before["bindings"]), 3200)
            by_key_before = {(r["case_id"], r["oracle_user_id"]): r for r in b_before["bindings"]}
            cases = _load_all_cases()
            for r_after in b_after["bindings"]:
                key = (r_after["case_id"], r_after["oracle_user_id"])
                r_before = by_key_before[key]
                for inv_key in (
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
                ):
                    self.assertEqual(r_after.get(inv_key), r_before.get(inv_key), (key, inv_key))
                case_dict = cases[r_after["case_id"]]
                self.assertEqual(
                    r_after["public_participant_id"],
                    case_dict["public_participant_ids"][r_after["oracle_user_id"]],
                    key,
                )

        code = f"""
import json, re
from pathlib import Path
from mubench.config import activate, profile
activate(profile("chat", "tool_augmented", transport="audio"))
from experiments.tau_multiuser_voice.models import MultiUserVoiceCase
from experiments.tau_multiuser_voice.virtual_tools import create_virtual_environment
from experiments.tau_multiuser_voice.business_participant_identifiers import configure_schemas, public_result
from run_tau_mu_voice_realtime import build_system_prompt

p = Path({str(ROOT / "cases/tool_augmented/travel_identity_02_multi_traveler_documents__g-large__a-clean__c-strong.json")!r})
c = MultiUserVoiceCase.model_validate_json(p.read_text())
env = create_virtual_environment(c.environment)
configure_schemas(env, c.environment.tool_names)
prompt = build_system_prompt(c, env, None, set(c.environment.tool_names))
for bad in ("extra1", "extra2", "extra3", "extra4", "extra5"):
    assert bad not in prompt, bad
schema_dump = json.dumps({{k: v.parameters for k, v in env.definitions.items()}})
for bad in ("primary", "live", "extra1", "extra2", "extra3", "extra4", "extra5"):
    assert not re.search(r"\\b" + bad + r"\\b", schema_dump), bad
vis = public_result(c, "update_traveler_passport", {{"document_record_id": "DOC-MU-002-P01", "actor_id": "primary", "requested_by": "primary", "user_id": "primary"}})
assert vis["actor_id"] == c.public_participant_id("primary")
assert vis["requested_by"] == c.public_participant_id("primary")
assert vis["user_id"] == c.public_participant_id("primary")
print("OK")
"""
        res = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(ROOT),
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("OK", res.stdout)



    def test_sage_and_cascade_wrappers_resolve_inside_repo(self) -> None:
        for rel_script in (
            "adapters/native/sage_tools/run_tool_augmented.py",
            "adapters/native/sage_tools/run_tool_free.py",
            "adapters/native/cascade/run_tool_augmented.py",
        ):
            sp = ROOT / rel_script
            self.assertTrue(sp.is_file(), rel_script)
            self.assertFalse(sp.parent.is_symlink(), f"{sp.parent} must not symlink outside repo")
            self.assertTrue(sp.resolve().is_relative_to(ROOT.resolve()), f"{sp} -> {sp.resolve()}")
            self.assertEqual(sp.resolve().parents[3], ROOT.resolve(), rel_script)

if __name__ == "__main__":
    unittest.main()
