from pathlib import Path
import os, subprocess, sys, json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mubench.config import environment, profile

rows = []
for provider, subset, arm, entry in [
    ("chat", "tool_augmented", None, "run_text_case.py"),
    ("native", "tool_free", None, "run_mu_logical_voice.py"),
    ("moss", "tool_free", None, "run_mu_logical_voice.py"),
    ("openai", "tool_augmented", None, "run_mu_logical_voice.py"),
    ("seeduplex", "tool_free", None, "run_mu_logical_voice.py"),
    ("seeduplex", "tool_augmented", None, "run_mu_logical_voice.py"),
    ("native", "tool_free", "serial", "run_audio_ablation.py"),
    ("moss", "tool_free", "serial", "run_audio_ablation.py"),
]:
    rt = profile(provider, subset, arm, "text" if provider == "chat" else "audio")
    args = [sys.executable, str(rt / entry), "--help"]
    if arm:
        args.extend(["--ablation-arm", arm])
    p = subprocess.run(args, cwd=ROOT, env=environment(rt, subset, arm, provider), capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(str(rt.relative_to(ROOT)) + ": " + p.stderr[-3000:])
    rows.append(str(rt.relative_to(ROOT)))

# Check env/* runner wrappers (sage_tools & cascade) resolve strictly inside ROOT
for rel_script, subset in [
    ("adapters/native/sage_tools/run_tool_augmented.py", "tool_augmented"),
    ("adapters/native/sage_tools/run_tool_free.py", "tool_free"),
    ("adapters/native/cascade/run_tool_augmented.py", "tool_augmented"),
    ("adapters/native/step_audio_2_mini/run_tool_augmented.py", "tool_augmented"),
    ("adapters/native/fun_audio_chat/run_tool_augmented.py", "tool_augmented"),
    ("adapters/native/sov_omni/run_tool_augmented.py", "tool_augmented"),
    ("adapters/native/lfm3_omni/run_tool_augmented.py", "tool_augmented"),
    ("adapters/native/sophon_realtime/run_tool_augmented.py", "tool_augmented"),
    ("adapters/native/qwen3_omni/run_tool_augmented.py", "tool_augmented"),
]:
    sp = ROOT / rel_script
    if not sp.is_file():
        raise RuntimeError(f"Missing entrypoint script: {sp}")
    if sp.parent.is_symlink() or sp.is_symlink():
        raise RuntimeError(f"Symlinked wrapper directory/file escapes ROOT: {sp}")
    if not sp.resolve().is_relative_to(ROOT.resolve()):
        raise RuntimeError(f"Entrypoint resolves outside ROOT: {sp} -> {sp.resolve()}")
    rt = profile("native", subset, None, "audio")
    p = subprocess.run([sys.executable, str(sp), "--help"], cwd=ROOT, env=environment(rt, subset, None, "native"), capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(rel_script + ": " + p.stderr[-3000:])
    rows.append(rel_script)

print(json.dumps({"entrypoint_imports_passed": rows}, indent=2))
