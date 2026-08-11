"""
NERfix — few-shot 번역 결과의 규칙 기반 인명 사후 교정 (API 호출 없음)

code/postprocess_ner.py 의 이식판. 로직은 동일하되 v2 정답지와 results/v2/ 를 쓴다.
원리: 정답 한글명이 번역문에 없으면, 성씨로 시작하고 길이가 같은 한글 덩어리를 찾아
      정답으로 치환한다. 후보가 여럿이면 hanja 라이브러리 음독과 일치하는 것만 바꾼다(보수적).

실행: paper/ 에서  python code/run_nerfix_v2.py
"""
import json, re, sys
from pathlib import Path

import hanja as hanja_lib

sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
V2 = BASE / "results" / "v2"

SRC = V2 / "results300_fewshot.jsonl"
OUT = V2 / "results300_nerfix.jsonl"

ev = json.load(open(DATA / "eval300_1925.json", encoding="utf-8"))

gt_path = DATA / "ner_groundtruth_300_v2.json"
raw = json.load(open(gt_path, encoding="utf-8"))
GT = {d: [(e["hanja"], e["kb_korean"] or e["hanja_korean"])
          for e in v["entities"] if (e["kb_korean"] or e["hanja_korean"])]
      for d, v in raw.items()}


def load(path):
    r = {}
    for line in open(path, encoding="utf-8"):
        try:
            d = json.loads(line)
            if "hypothesis" in d:
                r[d["id"]] = d
        except Exception:
            pass
    return r


def is_hangul(s):
    return bool(re.match(r"^[가-힣]+$", s))


def find_wrong(hyp, surname, n, correct):
    out = []
    for i in range(len(hyp)):
        if hyp[i] == surname:
            chunk = hyp[i:i + n]
            if len(chunk) == n and chunk != correct and is_hangul(chunk):
                out.append((i, chunk))
    return out


def apply_fix(hyp, hanja_form, correct):
    if correct in hyp:
        return hyp, False
    n = len(correct)
    if n < 2:
        return hyp, False
    cands = find_wrong(hyp, correct[0], n, correct)
    if not cands:
        return hyp, False
    if len(cands) == 1:
        pos, _ = cands[0]
        return hyp[:pos] + correct + hyp[pos + n:], True
    reading = hanja_lib.translate(hanja_form, "substitution")
    for pos, wrong in cands:
        if wrong == reading and wrong != correct:
            return hyp[:pos] + correct + hyp[pos + n:], True
    return hyp, False


few = load(SRC)
total = already = fixed = unfixable = 0

with open(OUT, "w", encoding="utf-8") as f:
    for eid in ev["ids"]:
        if eid not in few:
            continue
        row = dict(few[eid])
        hyp = row["hypothesis"]
        for hanja_form, correct in GT.get(eid, []):
            total += 1
            if correct in hyp:
                already += 1
                continue
            hyp, did = apply_fix(hyp, hanja_form, correct)
            if did:
                fixed += 1
            else:
                unfixable += 1
        row["hypothesis"] = hyp
        row["condition"] = "nerfix"
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print(f"전체 엔티티 : {total}")
print(f"  이미 정답 : {already} ({already/total*100:.1f}%)")
print(f"  교정 성공 : {fixed} ({fixed/total*100:.1f}%)")
print(f"  교정 불가 : {unfixable} ({unfixable/total*100:.1f}%)")
print(f"예상 ETS   : {(already+fixed)/total:.3f}  (교정 전 {already/total:.3f})")
print(f"저장: {OUT}")
