# Qwen-Audio-3.1-Live

This adapter targets Alibaba Cloud Model Studio's native **Qwen-Audio-3.1-Live** full-duplex WebSocket API (`model=qwen-audio-3.1-live`, official duplex frontend `qwen-audio-4.0-realtime-preview`, `turn_detection={"type": "duplex"}`).

- [Official model overview](https://help.aliyun.com/zh/model-studio/qwen-audio-3-1-live)
- [WebSocket access guide](https://help.aliyun.com/zh/model-studio/qwen-audio-live-websocket-access)
- [Client & Server events](https://help.aliyun.com/zh/model-studio/qwen-audio-live-client-events)

## Common benchmark contract & fairness

The ordinary Tool-Free and Tool-Augmented audio runners are used without changing case goals, event triggers, participant TTS, speaker registration, tool schemas, `caller_id`, simulator observations, time limits, or judges.

- **Pure native frontend tools (`delegation={"type": "client"}`)**: All benchmark tools are registered directly on the live voice model via `session.tools`. No external reasoning LLM (`qwen4-max` / Responses Mode) is invoked behind the adapter. Unsolicited `session.delegation.created` events are audited without fabricating answers.
- **Native lossless wideband PCM16**: 16 kHz mono PCM16LE input is streamed in deadline-locked 20 ms (`640 B`) packets via `session.input_audio.append` (zero telephony downsampling); 24 kHz mono PCM16LE output is received via `session.output_audio.delta` and retained natively. Final scoring and user planning observe ASR of played output (`assistant_native.wav`), never provider text deltas.
- **Pause vs. continuous full-duplex stream**: Pauses >1s send `session.input_audio.mute` (and `session.input_audio.unmute` on resume) without cancelling responses or replaying input PCM. Pure digital silence chunks (`max_abs <= 16`) emitted on the continuous duplex stream while the benchmark clock is frozen are audited and dropped so planner latency never creates artificial playback lag; voiced speech is always retained.
- **Native tool lifecycle**: Native frontend `session.event` (`response.output_item.added` / `.done`, `item.type="function_call"`) is deduplicated by `call_id` (conflicting duplicates raise technical errors) and answered via `session.item.create` (`item.type="function_call_output"`).
