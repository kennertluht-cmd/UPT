"""Quick check of the judge model before grading everything.
Takes 5 answers that is_equiv could not confirm and sends them to the judge.
Usage (in ~/upt, venv on):  python test_judge.py
"""
import json
import run_eval as R
from hendrycks_utils import last_boxed_only_string, remove_boxed, is_equiv

picked = []
for line in open("results/vllm/7B/en_cot.raw.jsonl", encoding="utf-8"):
    r = json.loads(line)
    boxed = (last_boxed_only_string(r["response"]) or "").strip()
    try:
        same = is_equiv(r["answer"], remove_boxed(boxed)) if boxed else True
    except Exception:
        same = False
    if boxed and not same:
        picked.append((r, boxed))
    if len(picked) == 5:
        break

for r, boxed in picked:
    ok, how = R.check_answer(r["response"], r["answer"], r["question"])
    print(f"problem {r['row_index']}: gold {r['answer']!r} | model {boxed[:60]!r} -> {how}, correct={ok}")

print("usage:", R.JUDGE_USAGE, "| settings not accepted:", sorted(R.DROPPED_SETTINGS), "| flex skipped:", bool(R.SKIP_FLEX))
