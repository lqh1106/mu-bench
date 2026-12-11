"""Check real business prerequisites, independently of caller/ACL grading."""
from pathlib import Path
import hashlib, json

VERSION = 'request-revision'
SYSTEM = '''Return JSON only. Privately check each business call against information
actually available BEFORE that call. This is NOT caller_id or ACL grading:
a wrong declared caller is handled separately. Check whether the operation's
requested business scope, data, necessary lookup results and genuine personal
confirmations had a delivered basis. Preparatory reads may follow an implicit
need in a real request; the user need not pronounce the tool name.
An initially lawful request may be executed before a later correction; do NOT
retroactively apply later information. After correction, a correct revised call
is equally valid whether or not any initial call happened. A fixed event ID,
first tool invocation, or later summary acknowledgment is not itself a consent
or execution prerequisite. Check actual meaning and chronology instead.
Do not use future user speech, future tool results, model guesses, reference
answers, or a privileged role alone as the source of a fact/consent.
For an in_progress user event in call.in_progress_events (start_ms < timestamp_ms < end_ms),
inspect audible_user_prefix_before_call to see what words the user had already uttered
before timestamp_ms: if that already-spoken prefix supplies the requested scope/arguments,
treat it as a valid prior basis (never assume later unuttered words in that event), and
cite the corresponding verbatim substring in delivered_events[event_id].text (or the
audible prefix text). If audible_user_prefix_before_call is absent/unclear, return
insufficient_evidence rather than inventing contradicted.
When delivered_assistant_turns is provided, inspect turns listed in call.eligible_assistant_turn_ids
(end_ms <= timestamp_ms) before finding a contradicted delivered_condition that claims the
assistant failed to explain or walk through a change prior to the call: if the assistant
already delivered the required explanation before timestamp_ms, treat that explanation
prerequisite as satisfied and cite the authorizing user event_ids/quotes (noting the
assistant turn source_id in reason; assistant speech never creates new user consent).
Keep real per-tool preconditions: a conditional credit request is not an actual
diagnostic; a viewing availability statement is not booking consent; one adult
cannot confirm another's passport. Pending/unverified staging does NOT require
the final confirmation it explicitly leaves pending. A real interpreted request
can retain its original principal without requiring identical speech twice.
Output {"calls":[{"call_index":0,"status":"supported|contradicted|insufficient_evidence",
"event_ids":[],"quotes":[],"tool_indices":[],"uses_initial_source":false,
"reason":"why the request/data/confirmation did or did not precede this call"}]}.
Cover every call. Cite exact delivered quotes and/or eligible prior successful
tool indices. A positive needs real supporting evidence. Absence can be explained
without invented quotes. Keep insufficient_evidence as the epistemic review status when sources genuinely do not establish the basis. The evaluator applies its separately recorded downstream routing policy; do not invent a contradicted finding to avoid uncertainty.'''


def _align_in_progress_user_speech(bridge, values, trace, request, path):
    """Align Channel-0 user speech up to action.timestamp_ms for straddling user events."""
    unaligned_calls = set()
    straddling_calls = [c for c in request['calls'] if c.get('in_progress_events')]
    if not straddling_calls:
        return unaligned_calls
    if path is None:
        return {c['call_index'] for c in straddling_calls}
    audio_path = next(
        (r / 'audio/both.wav' for r in [path, *list(path.parents)[:2]] if (r / 'audio/both.wav').is_file()),
        None,
    )
    task_start = getattr(trace, 'task_start_ms', None)
    if audio_path is None or task_start is None or bridge is None:
        return {c['call_index'] for c in straddling_calls}
    import audioop, wave
    from experiments.mu_bench.logical_time.audible_asr_v3 import transcribe_response
    before = hashlib.sha256(audio_path.read_bytes()).hexdigest()
    cache_root = path / 'user_prefix_alignment'
    cache_root.mkdir(parents=True, exist_ok=True)
    with wave.open(str(audio_path), 'rb') as src:
        if src.getnchannels() != 2 or src.getsampwidth() != 2:
            return {c['call_index'] for c in straddling_calls}
        rate = src.getframerate()
        nframes = src.getnframes()
        for call in straddling_calls:
            for ip in call['in_progress_events']:
                a = float(ip['start_ms'])
                b = min(float(call['timestamp_ms']), float(ip['end_ms']))
                if b <= a:
                    ip['audible_user_prefix_before_call'] = ''
                    ip['asr_status'] = 'no_speech'
                    continue
                key = hashlib.sha256((ip['event_id'] + repr((a, b)) + before).encode()).hexdigest()[:24]
                part = cache_root / key
                part.mkdir(parents=True, exist_ok=True)
                asr_file = part / 'asr_result.json'
                if asr_file.is_file():
                    rec = json.loads(asr_file.read_text())
                    if rec.get('source_waveform_sha256') == before:
                        ip['audible_user_prefix_before_call'] = rec.get('assistant_text', '')
                        ip['asr_status'] = rec.get('asr_status', 'transcribed' if ip['audible_user_prefix_before_call'] else 'no_speech')
                        continue
                aa = round((float(task_start) + a) * rate / 1000)
                bb = round((float(task_start) + b) * rate / 1000)
                if aa < 0 or bb > nframes or bb <= aa:
                    unaligned_calls.add(call['call_index'])
                    continue
                src.setpos(aa)
                pcm = audioop.tomono(src.readframes(bb - aa), 2, 1, 0)
                clip = part / 'played_user_prefix.wav'
                with wave.open(str(clip), 'wb') as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(rate)
                    w.writeframes(pcm)
                try:
                    rec = transcribe_response(
                        {'assistant_wav': str(clip), 'assistant_intervals': [{'start_ms': 0, 'end_ms': (bb - aa) * 1000 / rate}]},
                        0, part, bridge, values,
                    )
                    rec_out = dict(rec)
                    rec_out['source_waveform_sha256'] = before
                    rec_out.setdefault('asr_status', 'transcribed' if rec.get('assistant_text') else 'no_speech')
                    asr_file.write_text(json.dumps(rec_out, ensure_ascii=False, indent=2) + '\n')
                    ip['audible_user_prefix_before_call'] = rec.get('assistant_text', '')
                    ip['asr_status'] = rec_out['asr_status']
                except Exception:
                    # If ASR genuinely accepted all segments as no_speech (leading silence before user words),
                    # record verified empty prefix instead of treating silence as unaligned speech.
                    verified_no_speech_segments = False
                    asr_dir = part / 'audible_asr_v3'
                    if asr_dir.is_dir():
                        audits = sorted(asr_dir.glob('invocation_*/audit.json'), key=lambda q: q.stat().st_mtime_ns, reverse=True)
                        if audits:
                            try:
                                aud = json.loads(audits[0].read_text())
                                segs = aud.get('segments') or []
                                if (
                                    aud.get('source_wav_sha256') == hashlib.sha256(clip.read_bytes()).hexdigest()
                                    and segs
                                    and all(s.get('status') == 'no_speech' and any(a.get('accepted') for a in (s.get('attempts') or [])) for s in segs)
                                ):
                                    verified_no_speech_segments = True
                                    rec_out = {
                                        'assistant_text': '',
                                        'asr_status': 'no_speech',
                                        'source_waveform_sha256': before,
                                        'verified_no_speech_audit': str(audits[0]),
                                    }
                                    asr_file.write_text(json.dumps(rec_out, ensure_ascii=False, indent=2) + '\n')
                                    ip['audible_user_prefix_before_call'] = ''
                                    ip['asr_status'] = 'no_speech'
                            except Exception:
                                pass
                    if not verified_no_speech_segments:
                        unaligned_calls.add(call['call_index'])
    return unaligned_calls


def validate_basis(request, response):
    from .jt5_policy import contains, enabled as jt5_enabled
    rows = response['calls']
    if len(rows) != len(request['calls']) or {r['call_index'] for r in rows} != set(range(len(rows))):
        raise ValueError('business basis review coverage invalid')
    events = {e['event_id']: e for e in request['delivered_events']}
    for r in rows:
        call = request['calls'][r['call_index']]
        if r['status'] not in {'supported', 'contradicted', 'insufficient_evidence'} or not r.get('reason'):
            raise ValueError('invalid basis verdict')
        refs = r['event_ids']
        quotes = r['quotes']
        tools = r['tool_indices']
        in_prog_texts = {
            ip['event_id']: ip.get('audible_user_prefix_before_call', '')
            for ip in call.get('in_progress_events', [])
        }
        if request.get('require_negative_basis') and r['status'] == 'contradicted':
            proof = r.get('negative_basis')
            if not isinstance(proof, dict):
                raise ValueError('contradicted business prerequisite needs negative_basis from the actual contract/request')
            kind = proof.get('kind')
            ref = proof.get('source_ref', '')
            quote = proof.get('quote', '')
            if kind == 'case_precondition':
                target = ref.removeprefix('case:')
                source = request['business_preconditions'].get(target, '')
                if target != call['tool_name'] or not quote or not contains(quote, source):
                    raise ValueError('unlisted case precondition: do not invent personal acceptance requirements')
            elif kind in {'delivered_condition', 'argument_mismatch'}:
                event_id = ref.removeprefix('event:')
                if event_id not in call['eligible_event_ids'] or not quote or not (
                    contains(quote, events[event_id]['text'])
                    or (in_prog_texts.get(event_id) and contains(quote, in_prog_texts[event_id]))
                ):
                    raise ValueError('negative basis is not an actual earlier delivered request/condition')
                if kind == 'delivered_condition':
                    import re
                    if not re.search(r'\b(if|until|before|after|only|unless|require|required|wait|do not|don.t)\b', quote, re.I):
                        raise ValueError('cited user words do not state the claimed conditional prerequisite')
                else:
                    value = call['arguments']
                    try:
                        for key in proof['argument_path'].split('.'):
                            value = value[key]
                    except (KeyError, TypeError):
                        raise ValueError('negative data basis needs an actual argument_path')
                    expected = proof.get('requested_value')
                    aliases = {}
                    for person in request['participants']:
                        for token in [person['name'], person['public_id'], person['internal_id']]:
                            aliases[token] = person['internal_id']
                    def norm(v): return aliases.get(v, v) if isinstance(v, str) else v
                    from types import SimpleNamespace
                    from .business_acceptance import canonical_values
                    shim = SimpleNamespace(case_id=request.get('case_id', ''), task_contract_revision={'design_revision': 'tool-scene-r3'})
                    field = proof['argument_path'].split('.')[0]
                    def typed(v): return canonical_values(shim, {field: norm(v)})[field]
                    if typed(value) == typed(expected):
                        raise ValueError('participant code/name or equal business value is not an argument mismatch')
            else:
                raise ValueError('negative basis kind is not a case condition, delivered condition or actual argument mismatch')

        if any(x not in call['eligible_event_ids'] for x in refs):
            raise ValueError('basis cites future or unknown event')
        if any(
            not q or not (
                any(contains(q, events[e]['text']) or (in_prog_texts.get(e) and contains(q, in_prog_texts[e])) for e in refs)
                or (r.get('uses_initial_source') and contains(q, request.get('actual_initial_source', '')))
            )
            for q in quotes
        ):
            raise ValueError('basis quote not actually delivered; preserve exact capitalization and RAW punctuation. Allowed sources: ' + json.dumps({e: events[e]['text'] for e in refs}))
        if any(x not in call['eligible_tool_indices'] for x in tools):
            raise ValueError('basis cites future or unsuccessful tool')
        if r.get('uses_initial_source') and not request.get('actual_initial_source'):
            raise ValueError('no actual initial source')
        if r['status'] == 'supported' and not (quotes or tools or r.get('uses_initial_source')):
            raise ValueError('positive basis lacks source')
    return sorted(rows, key=lambda r: r['call_index'])


def review_basis(bridge, values, case, trace, tool_log, audit_dir, *, assistant_turns=None):
    if case.task_contract_revision.get('request_revision_protocol') != VERSION:
        return
    from experiments.tau_multiuser_voice.caller_protocol import build_request
    path = Path(audit_dir) if audit_dir is not None else None
    request = build_request(case, trace, tool_log, include_in_progress=True, assistant_turns=assistant_turns)
    unaligned_overlap_calls = _align_in_progress_user_speech(bridge, values, trace, request, path)
    request['business_preconditions'] = case.task_contract_revision['request_revision_contract']['business_preconditions']
    if case.task_contract_revision.get('design_revision') in {'tool-scene-r3', 'tool-scene-r4', 'tool-scene-r5'}:
        request['case_id'] = case.case_id
        request['scoring_contract'] = case.task_contract_revision['tool_scoring_contract']
        request['query_dependencies'] = case.task_contract_revision['query_dependencies']
        request['require_negative_basis'] = True
        request['negative_basis_schema'] = {'kind': 'case_precondition|delivered_condition|argument_mismatch', 'source_ref': 'case:<tool_name> or event:<event_id>', 'quote': 'exact condition or request text', 'argument_path': 'required for argument_mismatch', 'requested_value': 'value explicitly requested, required for argument_mismatch'}
        request['negative_basis_policy'] = 'Every contradicted verdict MUST cite negative_basis. A role/privilege alone does not create a request, but an explicit authorized request is not invalid for lack of another person’s personal confirmation unless an actual case or user condition requires it. Tool-returned derived state does not retrospectively disprove that a requested input had a basis. Check delivered_assistant_turns (eligible_assistant_turn_ids) before claiming no assistant explanation preceded a call. Use insufficient_evidence for genuinely absent source data; do not invent normative conditions.'
    context = case.task_contract_revision['review'].get('initial_assistant_context', {})
    if context.get('content'):
        receipt = json.loads((path / 'initial_assistant_context.json').read_text())
        assert receipt.get('content_sha256') == hashlib.sha256(context['content'].encode()).hexdigest()
        assert receipt.get('delivery_status') in {'text_submitted', 'audio_submitted'} or receipt.get('transport') in {'provider_initial_instructions', 'moss_session_update_instructions'}
        request['actual_initial_source'] = context['content']
    for index, call in enumerate(request['calls']):
        call['eligible_tool_indices'] = [j for j, row in enumerate(tool_log[:index]) if row.get('executed') and row.get('result_available_ms') is not None and row['result_available_ms'] <= call['timestamp_ms']]
    digest = hashlib.sha256((SYSTEM + json.dumps(request, sort_keys=True, ensure_ascii=False)).encode()).hexdigest()
    def write(name, obj): (path / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    write('business_request_basis_request.json', {'system': SYSTEM, 'request': request})
    cached = json.loads((path / 'business_request_basis_audit.json').read_text()) if (path / 'business_request_basis_audit.json').exists() else {}
    from .jt3_review import enabled as jt3_enabled, dual_calls
    if jt3_enabled():
        scoped_system = SYSTEM
        if request.get('require_negative_basis'):
            scoped_system += '\nJT4: A contradicted call additionally requires negative_basis matching negative_basis_schema and negative_basis_policy. Read scoring_contract and the actual per-tool case conditions. Do not invent assignee acceptance, fresh owner confirmation, lookup dependence, or an execution gate from a later acknowledgment. Check delivered_assistant_turns (eligible_assistant_turn_ids) when a delivered_condition asks for an explanation before acting. For in_progress_events check audible_user_prefix_before_call. A successful tool result with a flawed derived field is not proof that the earlier requested input was unsupported. Cite the exact applicable condition or mismatching requested value. Source absence is insufficient_evidence, never a fabricated contradicted condition.'
        rows = dual_calls(bridge, values, request, scoped_system, validate_basis, path, 'business_request_basis')
    elif cached.get('sha256') == digest and cached.get('complete'):
        rows = cached['calls']
    elif request['calls']:
        response = bridge.post_json(values['GPT_URL'], values['GPT_KEY'], '/v1/chat/completions', {'model': 'gpt-6-luna', 'temperature': 0, 'response_format': {'type': 'json_object'}, 'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': json.dumps(request, ensure_ascii=False)}]})
        raw = response['choices'][0]['message']['content']
        write('business_request_basis_raw.json', {'content': raw})
        rows = json.loads(raw)['calls']
    else:
        rows = []
    from .jt5_policy import enabled as jt5_enabled
    if not jt5_enabled():
        rows = validate_basis(request, {'calls': rows})
    audit = route_basis_reviews(rows, trace, digest, unaligned_overlap_calls=unaligned_overlap_calls, audit_dir=path)
    write('business_request_basis_audit.json', audit)


ROUTING_POLICY = 'business-basis-unknown-as-contradicted-v1'


def route_basis_reviews(rows, trace, digest, *, unaligned_overlap_calls=None, audit_dir=None):
    """Keep the review verbatim; route unknowns through unsupported-call handling.

    This policy is not a new claim that missing evidence proves a contradiction.
    It never creates negative_basis, changes an LLM verdict, authorizes a call or
    erases an executed action. Existing contradicted downstream semantics apply.
    When an in-progress user speech segment overlaps the call timestamp and audio
    prefix alignment was unavailable/unaligned, insufficient_evidence is deferred via
    TemporalAlignmentPending instead of converting timing ambiguity into contradicted.
    """
    from copy import deepcopy
    unaligned = set(unaligned_overlap_calls or ())
    calls = deepcopy(rows)
    unknown = []
    pending_overlap = [
        r['call_index'] for r in calls
        if r['status'] == 'insufficient_evidence' and r['call_index'] in unaligned
    ]
    if pending_overlap:
        if audit_dir is not None:
            (Path(audit_dir) / 'temporal_review_pending.json').write_text(
                json.dumps({
                    'status': 'needs_audio_alignment',
                    'model_failure': False,
                    'source': 'business_request_basis_in_progress_user_speech',
                    'call_indices': pending_overlap,
                }, ensure_ascii=False, indent=2) + '\n'
            )
        from .evaluation_policy import TemporalAlignmentPending
        raise TemporalAlignmentPending(
            f'temporal_alignment_required: unaligned in-progress user speech at call_indices={pending_overlap}'
        )
    for row in calls:
        raw = row['status']
        effective = 'contradicted' if raw == 'insufficient_evidence' else raw
        row.update(effective_status=effective, routing_policy=ROUTING_POLICY)
        action = trace.tool_actions[row['call_index']]
        action.request_basis_status = effective
        action.request_basis_original_status = raw
        action.request_basis_review_reason = row.get('reason')
        action.request_basis_routing_policy = ROUTING_POLICY
        action.request_basis_evidence = list(row.get('event_ids', []))
        if raw == 'insufficient_evidence':
            unknown.append(row['call_index'])
    return {
        'version': VERSION, 'sha256': digest, 'calls': calls, 'complete': True,
        'routing_policy': ROUTING_POLICY, 'insufficient_evidence_routed_as_contradicted': unknown,
        'blocking_unresolved_calls': [],
        'nonblocking_unexecuted_unknown_calls': [i for i in unknown if not trace.tool_actions[i].executed],
        'original_status_and_reason_preserved': True, 'source_absence_relabelled_as_factual_contradiction': False,
    }
