"""
ETS 검증 스크립트 — 표 4-3/4-4/4-5 재현 + McNemar 정확검정

보고서 본문의 교차분류표를 원본 결과 파일에서 다시 계산하고,
조건 간 ETS 차이가 통계적으로 유의한지 paired McNemar exact test로 검정한다.

실행: paper/ 에서  python code/verify_ets.py
"""
import json, sys, math, collections
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

BASE    = Path(__file__).resolve().parent.parent
DATA    = BASE / "data"
RESULTS = BASE / "results"

FILES = {
    "baseline":   "results300_baseline.jsonl",
    "few-shot":   "results300_fewshot.jsonl",
    "few+nerfix": "results300_fewshot_nerfix.jsonl",
    "nerinject":  "results300_few_nerinject.jsonl",
}


def load(name):
    ok, err = {}, {}
    for line in open(RESULTS / name, encoding="utf-8"):
        try:
            d = json.loads(line)
        except Exception:
            continue
        if "hypothesis" in d:
            ok[d["id"]] = d["hypothesis"]
        elif "error" in d:
            err[d["id"]] = d["error"]
    return ok, err


L, E = {}, {}
for cond, fn in FILES.items():
    L[cond], E[cond] = load(fn)

data = json.load(open(DATA / "eval300_1925.json", encoding="utf-8"))
gt   = json.load(open(DATA / "ner_groundtruth_300.json", encoding="utf-8"))
corp = {e["id"]: e for e in data["corpus"]}
inv  = json.load(open(DATA / "kb" / "inverted_index_injo.json", encoding="utf-8"))

# ── 결측 진단 ────────────────────────────────────────────────────
print("=" * 70)
print("1. 조건별 완료 건수 및 결측 원인")
print("=" * 70)
for cond in FILES:
    print(f"  {cond:12s} {len(L[cond]):3d}/300")

missing = [i for i in data["ids"] if i not in L["nerinject"]]
if missing:
    lens = [len(corp[i]["original"]) for i in missing]
    all_lens = sorted(len(e["original"]) for e in data["corpus"])
    print(f"\n  nerinject 결측 {len(missing)}건:")
    for i in missing:
        print(f"    {i}  엔티티 {len(gt.get(i, [])):2d}개  원문 {len(corp[i]['original']):4d}자"
              f"  | {E['nerinject'].get(i, 'NO RECORD')[:40]}")
    print(f"\n  결측 평균 길이 {sum(lens)/len(lens):.1f}자"
          f"  vs 전체 평균 {sum(all_lens)/len(all_lens):.1f}자"
          f" (중앙값 {all_lens[len(all_lens)//2]}자)")
    print(f"  손실 엔티티 {sum(len(gt.get(i, [])) for i in missing)}개")

# ── 교차분류 ─────────────────────────────────────────────────────
common  = [i for i in data["ids"] if all(i in L[c] for c in FILES)]
ids_ent = [i for i in common if gt.get(i)]

rows = [(i, h, k, k in L["baseline"][i], k in L["nerinject"][i], h in inv)
        for i in ids_ent for _, h, k in gt[i]]

print("\n" + "=" * 70)
print(f"2. 교차분류 (Baseline vs NERinject) | 기사 {len(ids_ent)}개 / 엔티티 {len(rows)}개")
print("=" * 70)


def crosstab(sub, label):
    c = collections.Counter((r[3], r[4]) for r in sub)
    n = len(sub)
    if not n:
        return
    both  = c[(True, True)]
    gain  = c[(False, True)]
    harm  = c[(True, False)]
    fail  = c[(False, False)]
    print(f"\n  [{label}] n={n}")
    print(f"    ① 둘 다 정답        {both:4d}  ({both/n*100:5.1f}%)")
    print(f"    ② NER 순수 기여     {gain:4d}  ({gain/n*100:5.1f}%)")
    print(f"    ③ NER 역효과        {harm:4d}  ({harm/n*100:5.1f}%)")
    print(f"    ④ 둘 다 오답        {fail:4d}  ({fail/n*100:5.1f}%)")
    print(f"    ETS-B  baseline {(both+harm)/n:.4f}  →  nerinject {(both+gain)/n:.4f}")


crosstab(rows, "전체")
crosstab([r for r in rows if r[5]], "KB 등재")
crosstab([r for r in rows if not r[5]], "KB 미등재")

# ── McNemar 정확검정 ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("3. McNemar exact test (paired, two-sided)")
print("=" * 70)


def vec(cond, ids):
    return [k in L[cond][i] for i in ids for _, _, k in gt[i]]


def mcnemar(a, b, label):
    b01 = sum(1 for x, y in zip(a, b) if x and not y)   # 악화
    b10 = sum(1 for x, y in zip(a, b) if y and not x)   # 개선
    n = b01 + b10
    if n == 0:
        print(f"  {label:32s} 불일치 없음")
        return
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b01, b10) + 1)) / 2 ** n)
    mark = "유의함" if p < 0.05 else "유의하지 않음"
    print(f"  {label:32s} 개선 {b10:3d} / 악화 {b01:3d}  p={p:.3g}  ({mark})")


ids225 = [i for i in data["ids"]
          if gt.get(i) and all(i in L[c] for c in ["baseline", "few-shot", "few+nerfix"])]
print(f"\n  [n={len(vec('baseline', ids225))} 엔티티 / 기사 {len(ids225)}개]")
mcnemar(vec("baseline", ids225), vec("few-shot", ids225),   "baseline → few-shot")
mcnemar(vec("few-shot", ids225), vec("few+nerfix", ids225), "few-shot → few+nerfix")

print(f"\n  [n={len(rows)} 엔티티 / 기사 {len(ids_ent)}개 — NERinject 포함 통제 비교]")
mcnemar(vec("baseline", ids_ent),   vec("nerinject", ids_ent), "baseline → nerinject")
mcnemar(vec("few-shot", ids_ent),   vec("nerinject", ids_ent), "few-shot → nerinject")
mcnemar(vec("few+nerfix", ids_ent), vec("nerinject", ids_ent), "few+nerfix → nerinject")
