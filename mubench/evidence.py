"""Check persisted handoff evidence before any offline judge API request."""
from pathlib import Path
import json


def validate_judge_input(directory, transport):
    directory = Path(directory)
    required = ('reviewed_case.json', 'final_trace.before_judge.json',
                'assistant_turns.before_judge.json', 'tool_log.before_judge.json')
    if transport == 'text':
        phase = json.loads((directory / 'phase.json').read_text()).get('phase')
        if phase not in ('judge', 'complete'):
            raise ValueError('Text interaction has not reached the judge handoff')
        if phase == 'complete':
            score = json.loads((directory / 'score.json').read_text())
            if type(score.get('task_success')) is not bool:
                raise ValueError('Completed text evidence lacks a task verdict')
        required += ('registration_text.json', 'text_transport_marker.json', 'history.json')
    for name in required:
        json.loads((directory / name).read_text())
