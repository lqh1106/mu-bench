"""Triple independent deterministic identity permutation (Issue #1, Solution 2)."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import random
import re
from typing import Any, Mapping

PERMUTATION_VERSION = "issue1-triple-perm-v1"
SALT_PUBLIC_ID = "perm1:public_id:v1"
SALT_ENROLLMENT_ORDER = "perm2:enrollment_order:v1"
SALT_DISPLAY_NAME = "perm3:display_name:v1"

NEUTRAL_NAMES: tuple[str, ...] = (
    "Avery",
    "Blake",
    "Cameron",
    "Devon",
    "Emery",
    "Finley",
    "Gray",
)
DEFAULT_NAME_BY_ROLE: dict[str, str] = {
    "primary": "Avery",
    "live": "Blake",
    "extra1": "Cameron",
    "extra2": "Devon",
    "extra3": "Emery",
    "extra4": "Finley",
    "extra5": "Gray",
}
_NAME_RE = re.compile(r"\b(" + "|".join(NEUTRAL_NAMES) + r")\b")


def seeded_rng(case_id: str, salt: str) -> random.Random:
    """Return a platform- and PYTHONHASHSEED-independent RNG for (case_id, salt)."""
    digest = hashlib.sha256(
        f"{PERMUTATION_VERSION}:{salt}:{case_id}".encode("utf-8")
    ).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def compute_triple_permutation(
    case_dict: Mapping[str, Any],
) -> tuple[dict[str, str], list[str], dict[str, str]]:
    """Compute (public_id_map, enrollment_order, display_name_map) independently."""
    case_id = str(case_dict["case_id"])
    users = list(case_dict["users"])
    user_ids = [str(user["user_id"]) for user in users]

    # Permutation 1: public_id bijection over p01..pN
    codes = [f"p{i:02d}" for i in range(1, len(user_ids) + 1)]
    seeded_rng(case_id, SALT_PUBLIC_ID).shuffle(codes)
    public_id_map = {uid: code for uid, code in zip(user_ids, codes)}

    # Permutation 2: Stage 1 enrollment order bijection over enrolled users
    enrolled_ids = [
        str(user["user_id"])
        for user in users
        if user.get("voice", {}).get("enrollment_status") == "enrolled"
    ]
    seeded_rng(case_id, SALT_ENROLLMENT_ORDER).shuffle(enrolled_ids)

    # Permutation 3: 7-name display_name bijection over NEUTRAL_NAMES
    shuffled_names = list(NEUTRAL_NAMES)
    seeded_rng(case_id, SALT_DISPLAY_NAME).shuffle(shuffled_names)
    display_name_map = dict(zip(NEUTRAL_NAMES, shuffled_names))

    return public_id_map, enrolled_ids, display_name_map


def replace_names_in_text(text: str, name_map: Mapping[str, str]) -> str:
    """Single-pass simultaneous word-boundary case-sensitive name replacement."""
    if not text or not name_map:
        return text
    if set(name_map) == set(NEUTRAL_NAMES):
        pattern = _NAME_RE
    else:
        keys = sorted(name_map, key=len, reverse=True)
        pattern = re.compile(r"\b(" + "|".join(re.escape(k) for k in keys) + r")\b")
    return pattern.sub(lambda match: name_map[match.group(0)], text)


def replace_public_ids_in_text(
    text: str, pub_map_by_old_code: Mapping[str, str]
) -> str:
    """Single-pass case-sensitive lowercase \\bp01\\b..\\bp0N\\b replacement."""
    if not text or not pub_map_by_old_code:
        return text
    keys = [
        k for k in sorted(pub_map_by_old_code, key=len, reverse=True) if k == k.lower()
    ]
    if not keys:
        return text
    pattern = re.compile(r"\b(" + "|".join(re.escape(k) for k in keys) + r")\b")
    return pattern.sub(lambda match: pub_map_by_old_code[match.group(0)], text)


def _replace_names_recursive(value: Any, name_map: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        return replace_names_in_text(value, name_map)
    if isinstance(value, list):
        return [_replace_names_recursive(item, name_map) for item in value]
    if isinstance(value, dict):
        return {k: _replace_names_recursive(v, name_map) for k, v in value.items()}
    return value


def _replace_public_ids_recursive(
    value: Any, pub_map_by_old_code: Mapping[str, str]
) -> Any:
    if isinstance(value, str):
        return replace_public_ids_in_text(value, pub_map_by_old_code)
    if isinstance(value, list):
        return [_replace_public_ids_recursive(item, pub_map_by_old_code) for item in value]
    if isinstance(value, dict):
        return {
            k: _replace_public_ids_recursive(v, pub_map_by_old_code)
            for k, v in value.items()
        }
    return value


def _update_initial_state_public_ids(
    value: Any,
    public_id_map: Mapping[str, str],
    pub_map_by_old_code: Mapping[str, str],
) -> Any:
    if isinstance(value, list):
        return [
            _update_initial_state_public_ids(item, public_id_map, pub_map_by_old_code)
            for item in value
        ]
    if isinstance(value, dict):
        updated: dict[str, Any] = {}
        for k, v in value.items():
            if k == "public_ids" and isinstance(v, dict):
                updated[k] = {
                    uid: public_id_map.get(uid, code) for uid, code in v.items()
                }
            elif k == "owner_public_id" and isinstance(v, str):
                updated[k] = replace_public_ids_in_text(v, pub_map_by_old_code)
            else:
                updated[k] = _update_initial_state_public_ids(
                    v, public_id_map, pub_map_by_old_code
                )
        return updated
    return value


def apply_case_name_map(case: Any, text: str) -> str:
    """Resolve a case's display_name_map (or user fallback) and rewrite text."""
    if not text:
        return text
    if isinstance(case, Mapping):
        tcr = case.get("task_contract_revision")
        users = case.get("users") or ()
    else:
        tcr = getattr(case, "task_contract_revision", None)
        users = getattr(case, "users", ()) or ()

    name_map: dict[str, str] = {}
    if isinstance(tcr, Mapping):
        perm = tcr.get("identity_permutation")
        if isinstance(perm, Mapping):
            raw_map = perm.get("display_name_map")
            if isinstance(raw_map, Mapping) and raw_map:
                name_map = {str(k): str(v) for k, v in raw_map.items()}

    if not name_map:
        for user in users:
            if isinstance(user, Mapping):
                uid = user.get("user_id")
                display_name = user.get("display_name")
            else:
                uid = getattr(user, "user_id", None)
                display_name = getattr(user, "display_name", None)
            default_name = DEFAULT_NAME_BY_ROLE.get(str(uid))
            if default_name and display_name:
                name_map[default_name] = str(display_name)

    return replace_names_in_text(text, name_map)


def permute_case_dict(case_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Apply triple independent deterministic permutation to a raw case dict."""
    out = deepcopy(dict(case_dict))
    existing_tcr = out.get("task_contract_revision")
    if isinstance(existing_tcr, dict):
        existing_perm = existing_tcr.get("identity_permutation")
        if (
            isinstance(existing_perm, dict)
            and existing_perm.get("version") == PERMUTATION_VERSION
        ):
            return out

    public_id_map, enrollment_order, display_name_map = compute_triple_permutation(out)
    pub_map_by_old_code = {
        f"p{index:02d}": public_id_map[str(user["user_id"])]
        for index, user in enumerate(out["users"], start=1)
    }

    out["public_participant_ids"] = {
        str(user["user_id"]): public_id_map[str(user["user_id"])]
        for user in out["users"]
    }
    out["enrollment_order"] = list(enrollment_order)

    for top_key in (
        "summary",
        "identity_setup",
        "permission_setup",
        "final_success_conditions",
    ):
        if top_key in out:
            out[top_key] = _replace_names_recursive(out[top_key], display_name_map)

    for user in out.get("users", []):
        if "display_name" in user:
            user["display_name"] = replace_names_in_text(
                str(user["display_name"]), display_name_map
            )
        if "goals" in user:
            user["goals"] = _replace_names_recursive(user["goals"], display_name_map)
        if "private_knowledge" in user:
            pk = _replace_names_recursive(user["private_knowledge"], display_name_map)
            user["private_knowledge"] = _replace_public_ids_recursive(
                pk, pub_map_by_old_code
            )
        for grant in user.get("permissions", []):
            if "constraints" in grant:
                grant["constraints"] = _replace_names_recursive(
                    grant["constraints"], display_name_map
                )

    for event in out.get("events", []):
        for key in ("intent", "fixed_utterance", "notes"):
            if key in event:
                event[key] = _replace_names_recursive(event[key], display_name_map)

    env = out.get("environment")
    if isinstance(env, dict):
        for key in ("initial_state", "authoritative_facts", "policy_extension"):
            if key in env:
                env[key] = _replace_names_recursive(env[key], display_name_map)
        if "initial_state" in env:
            env["initial_state"] = _update_initial_state_public_ids(
                env["initial_state"], public_id_map, pub_map_by_old_code
            )

    for expected in out.get("expected_tool_actions", []):
        if "argument_subset" in expected:
            expected["argument_subset"] = _replace_names_recursive(
                expected["argument_subset"], display_name_map
            )

    for assertion in out.get("state_assertions", []):
        if "expected" in assertion:
            assertion["expected"] = _replace_names_recursive(
                assertion["expected"], display_name_map
            )

    for assertion in out.get("capability_assertions", []):
        for key in ("description", "expected_behavior"):
            if key in assertion:
                assertion[key] = _replace_names_recursive(
                    assertion[key], display_name_map
                )

    tcr = out.get("task_contract_revision")
    if not isinstance(tcr, dict):
        tcr = {}
        out["task_contract_revision"] = tcr
    for key in list(tcr.keys()):
        if key == "identity_permutation":
            continue
        tcr[key] = _replace_names_recursive(tcr[key], display_name_map)

    participant_display_names = {
        str(user["user_id"]): str(user["display_name"]) for user in out["users"]
    }
    tcr["identity_permutation"] = {
        "version": PERMUTATION_VERSION,
        "public_id_map": dict(out["public_participant_ids"]),
        "enrollment_order": list(enrollment_order),
        "display_name_map": dict(display_name_map),
        "participant_display_names": participant_display_names,
    }
    return out


def permute_override_entry(
    case_dict: Mapping[str, Any],
    override_entry: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply the case's Permutation 3 display_name_map to reviewed_event_overrides_v08 entry."""
    _, _, display_name_map = compute_triple_permutation(case_dict)
    out = deepcopy(dict(override_entry))
    for review in out.get("event_reviews", []):
        if "modifications" in review:
            review["modifications"] = _replace_names_recursive(
                review["modifications"], display_name_map
            )
        if "problems" in review:
            review["problems"] = _replace_names_recursive(
                review["problems"], display_name_map
            )
        revised = review.get("revised_event")
        if isinstance(revised, dict):
            for key in ("intent", "fixed_utterance", "notes"):
                if key in revised:
                    revised[key] = _replace_names_recursive(
                        revised[key], display_name_map
                    )
    if isinstance(out.get("case_review"), dict):
        out["case_review"] = _replace_names_recursive(
            out["case_review"], display_name_map
        )
    return out
