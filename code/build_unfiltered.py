"""
E5 — 무필터 대조셋 구축

원 평가셋은 `3,000 무작위 → dedup → 기준모델 BLEU>=20 필터 → 길이×문체 층화 → 300` 으로
만들어졌다. BLEU 필터는 기준 모델이 이미 잘 번역한 문서만 남기므로 절대 성능이 상향
편향된다. 이 스크립트는 **층화는 그대로 유지하고 필터만 제거**해 대조셋을 만든다.

조작 변인이 필터 하나뿐이어야 하므로 층화를 빼면 안 된다. 층화를 빼면 필터와 층화가
동시에 달라져 "필터가 원인"이라는 주장 자체가 성립하지 않는다.

seed 는 42 를 재사용하지 않는다. 42 는 원 평가셋이 뽑았던 바로 그 3,000 개 풀을 다시
뽑으므로 대조군이 실험군과 상관된다.

실행: paper/ 에서  python code/build_unfiltered.py
"""
import collections, json, math, random, sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
POP = BASE.parent / "sillok_crawler" / "ablation5way" / "Merged_Corpus_Final.json"
OUT = DATA / "eval300_unfiltered.json"
SEED = 20250729
N = 300

assert POP.exists(), f"모집단 코퍼스가 없다: {POP}"

# ── 층화 분류기 (검증된 정의 — 수정 금지) ──────────────────────
def classify_length(o):
    n = len(o)
    return "XS" if n < 50 else "S" if n < 150 else "M" if n < 350 else "L"


PATTERN_CUES = [
    ("REP", ["啓曰"]),
    ("MEM", ["狀啓"]),
    ("DEN", ["不許", "不允"]),
    ("APT", ["除授", "拜"]),
    ("APR", ["依允"]),
    ("ROY", ["傳敎", "下敎"]),
]


def classify_pattern(o):
    for tag, cues in PATTERN_CUES:
        if any(c in o for c in cues):
            return tag
    return "GEN"


# ── 검증: 기존 300건에서 공표 분포가 재현되는가 ────────────────
ev = json.load(open(DATA / "eval300_1925.json", encoding="utf-8"))
LEN_PUB = {"XS": 133, "S": 104, "M": 43, "L": 20}
PAT_PUB = {"GEN": 142, "REP": 135, "DEN": 9, "MEM": 7, "ROY": 3, "APT": 2, "APR": 2}
lc = collections.Counter(classify_length(e["original"]) for e in ev["corpus"])
pc = collections.Counter(classify_pattern(e["original"]) for e in ev["corpus"])
print("분류기 검증 — 기존 300건")
print(f"  길이 {dict(lc)}  vs 공표 {LEN_PUB}")
print(f"  패턴 {dict(pc)}  vs 공표 {PAT_PUB}")
assert all(lc[k] == v for k, v in LEN_PUB.items()), "길이 분포 불일치"
err = sum(abs(pc[k] - v) for k, v in PAT_PUB.items())
print(f"  패턴 총 절대오차 {err} (허용 <=6)")
assert err <= 6, "패턴 분포 오차 과다"

# ── 모집단 로드 · dedup ────────────────────────────────────────
pop = json.load(open(POP, encoding="utf-8"))["corpus"]
print(f"\n모집단 {len(pop):,}쌍")
seen, dedup = set(), []
for e in pop:
    r = e.get("reference") or e.get("translation") or ""
    o = e.get("original") or ""
    if not r or not o or r in seen:
        continue
    seen.add(r)
    dedup.append({"id": e["id"], "date": e.get("date", ""), "original": o, "reference": r})
print(f"reference 중복 제거 후 {len(dedup):,}쌍  (BLEU 필터 미적용)")

# 원 평가셋과 겹치는 id 는 배제 — 독립 표본이어야 한다
used = set(ev["ids"])
dedup = [e for e in dedup if e["id"] not in used]
print(f"원 평가셋 id 제외 후 {len(dedup):,}쌍")

# ── 길이×문체 교차 셀 비례 층화 ────────────────────────────────
cells = collections.defaultdict(list)
for e in dedup:
    cells[(classify_length(e["original"]), classify_pattern(e["original"]))].append(e)

total = len(dedup)
quota = {k: N * len(v) / total for k, v in cells.items()}
alloc = {k: int(math.floor(q)) for k, q in quota.items()}
rem = N - sum(alloc.values())
for k, _ in sorted(quota.items(), key=lambda x: -(x[1] - math.floor(x[1])))[:rem]:
    alloc[k] += 1

rng = random.Random(SEED)
sample = []
for k in sorted(cells):
    take = min(alloc.get(k, 0), len(cells[k]))
    if take:
        sample += rng.sample(cells[k], take)
rng.shuffle(sample)
sample = sample[:N]
print(f"\n층화 표본 {len(sample)}건  (seed {SEED})")


def kl(p, q):
    keys = set(p) | set(q)
    sp, sq = sum(p.values()) or 1, sum(q.values()) or 1
    s = 0.0
    for k in keys:
        a = p.get(k, 0) / sp
        b = q.get(k, 0) / sq
        if a > 0 and b > 0:
            s += a * math.log(a / b)
    return s


sl = collections.Counter(classify_length(e["original"]) for e in sample)
sp = collections.Counter(classify_pattern(e["original"]) for e in sample)
pl = collections.Counter(classify_length(e["original"]) for e in dedup)
pp = collections.Counter(classify_pattern(e["original"]) for e in dedup)
print(f"  길이 {dict(sl)}   KL(표본‖모집단) {kl(sl, pl):.4f}")
print(f"  패턴 {dict(sp)}   KL {kl(sp, pp):.4f}")
print(f"\n[대조] 원 평가셋 길이 {dict(lc)} · 패턴 {dict(pc)}")

json.dump({"n": len(sample), "seed": SEED,
           "note": "층화 유지 · BLEU 필터 제거 · 원 평가셋 id 배제",
           "ids": [e["id"] for e in sample], "corpus": sample},
          open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"\n저장: {OUT}")
print("다음: python code/crawl_groundtruth_v2.py --eval eval300_unfiltered.json")
