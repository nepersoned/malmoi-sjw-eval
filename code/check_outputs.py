"""
출력 건전성 점검 — 빈 출력·절단·길이 편향을 한 번에 잡는다.

Gemma 4 계열은 thinking을 끌 수 없고(thinkingBudget 미지원) thought 토큰이
출력 예산을 소비하므로, max_tokens 가 모자라면 사고만 하다 잘려 빈 출력이 된다.
그 결측은 무작위가 아니라 **긴 문서에 몰리므로(MNAR)** 반드시 길이와 함께 본다.

실행:
    python code/check_outputs.py                 # results/v2 점검
    python code/check_outputs.py results/multimodel
"""
import json, statistics, sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
TARGET = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / "results" / "v2"
if not TARGET.is_absolute():
    TARGET = BASE / TARGET

MIN_LEN = 5          # 이보다 짧으면 빈 출력으로 본다
EXPECTED = 300

ev = json.load(open(DATA / "eval300_1925.json", encoding="utf-8"))
corp = {e["id"]: e for e in ev["corpus"]}

gt_path = DATA / "ner_groundtruth_300_v2.json"
if gt_path.exists():
    _g = json.load(open(gt_path, encoding="utf-8"))
    NENT = {d: len(v["entities"]) for d, v in _g.items()}
else:
    _g = json.load(open(DATA / "ner_groundtruth_300.json", encoding="utf-8"))
    NENT = {d: len(v) for d, v in _g.items()}


def bucket(n):
    return "XS" if n < 50 else "S" if n < 150 else "M" if n < 350 else "L"


files = sorted(TARGET.glob("*.jsonl"))
if not files:
    print(f"jsonl 없음: {TARGET}")
    sys.exit(1)

print(f"점검 대상: {TARGET}\n")
W = 96
print("=" * W)
print(f"{'파일':34s} {'정상':>5} {'빈출력':>6} {'에러':>5} {'미처리':>6} {'평균길이':>8} {'length중단':>10}")
print("-" * W)

problems = []
for f in files:
    ok, empty, err = {}, [], []
    fin_len = 0
    for line in open(f, encoding="utf-8"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if "error" in r:
            err.append(r["id"])
            continue
        h = r.get("hypothesis", "")
        if r.get("finish_reason") == "length":
            fin_len += 1
        if len(h) < MIN_LEN:
            empty.append(r["id"])
        else:
            ok[r["id"]] = h
    missing = EXPECTED - len(ok) - len(set(empty)) - len(set(err))
    avg = statistics.mean(len(v) for v in ok.values()) if ok else 0
    print(f"{f.name:34s} {len(ok):5d} {len(set(empty)):6d} {len(set(err)):5d} "
          f"{max(missing,0):6d} {avg:8.0f} {fin_len:10d}")
    if empty or err:
        problems.append((f.name, sorted(set(empty)), sorted(set(err))))

print("=" * W)

# ── 결측의 길이 편향 (MNAR 진단) ────────────────────────────────
if problems:
    print("\n[결측 길이 편향 진단]")
    all_len = [len(e["original"]) for e in corp.values()]
    print(f"  전체 모집단: 평균 {statistics.mean(all_len):.0f}자 "
          f"· 중앙값 {statistics.median(all_len):.0f}자")
    for name, empty, err in problems:
        bad = sorted(set(empty) | set(err))
        if not bad:
            continue
        L = [len(corp[i]["original"]) for i in bad if i in corp]
        ents = sum(NENT.get(i, 0) for i in bad)
        dist = {}
        for i in bad:
            if i in corp:
                dist[bucket(len(corp[i]["original"]))] = dist.get(bucket(len(corp[i]["original"])), 0) + 1
        ratio = statistics.mean(L) / statistics.mean(all_len) if L else 0
        flag = "⚠ MNAR 의심" if ratio > 1.3 else "무작위로 보임"
        print(f"\n  {name}  결측 {len(bad)}건 · 손실 엔티티 {ents}개")
        print(f"    평균 길이 {statistics.mean(L):.0f}자 (모집단의 {ratio:.1f}배) → {flag}")
        print(f"    길이 분포 {dist}")
        print(f"    예시 id: {bad[:5]}")
    print("\n  → 대응: max_tokens 상향 후 결측분만 재실행(러너가 이어받는다).")
    print("     재실행 후에도 남으면 각주로 MNAR 가능성을 명시할 것.")
else:
    print("\n✅ 빈 출력·에러 없음. 전 조건 정상.")

# ── 조건 간 공통 완주 교집합 ────────────────────────────────────
sets = []
for f in files:
    s = set()
    for line in open(f, encoding="utf-8"):
        try:
            r = json.loads(line)
            if len(r.get("hypothesis", "")) >= MIN_LEN:
                s.add(r["id"])
        except Exception:
            pass
    sets.append((f.stem, s))

if len(sets) > 1:
    common = set.intersection(*[s for _, s in sets])
    print(f"\n[공통 완주] {len(common)}/{EXPECTED}건")
    if len(common) < EXPECTED:
        L = [len(corp[i]["original"]) for i in common if i in corp]
        if L:
            print(f"  공통군 평균 길이 {statistics.mean(L):.0f}자 "
                  f"(모집단 {statistics.mean([len(e['original']) for e in corp.values()]):.0f}자)")
        print("  ⚠ 교집합으로 채점하면 분모가 줄고 길이 편향이 들어간다. "
              "결측을 채운 뒤 전량으로 채점할 것.")
