"""
6지표 채점 — BLEU(c) · chrF(c) · BLEU(m) · chrF(m) · ETS-naive · ETS-F1

지표마다 n 이 다르다는 사실을 표에 그대로 드러낸다.
  - BLEU/chrF 계열 : 완주한 문서 전부
  - ETS 계열       : 채점용 정답지(전문가 태그)에 엔티티가 있는 문서만

ETS-naive : 정답 독음이 번역문에 등장하면 정답 (v1 방식, recall 단독)
ETS-F1    : recall + 과잉생성 페널티(KoBE 의 ECP 계열) + 1글자 엔티티 제외
            → Alam et al.(2021) 이 실증한 "용어를 갖다 붙이기만 하는" 시스템을 잡기 위함

실행: paper/ 에서  python code/score6.py [조건 ...]
"""
import json, re, sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
V2 = BASE / "results" / "v2"

CONDS = sys.argv[1:] or ["baseline", "fewshot", "nerfix", "nerinject"]
MIN_LEN = 5

ev = json.load(open(DATA / "eval300_1925.json", encoding="utf-8"))
REF = {e["id"]: e["reference"] for e in ev["corpus"]}

# 채점용 정답지 — 전문가 태그 (주입 소스와 분리)
gt = json.load(open(DATA / "ner_groundtruth_300_v2.json", encoding="utf-8"))
GOLD = {}
for d, v in gt.items():
    items = []
    for e in v["entities"]:
        k = e["kb_korean"] or e["hanja_korean"]
        if k:
            items.append((e["hanja"], k, bool(e["kb_korean"])))
    if items:
        GOLD[d] = items

# 주입 집합 — 순환/독립 구분용
inj = json.load(open(DATA / "ner_gold_inject_300.json", encoding="utf-8"))
INJECTED = {(d, e["hanja"]) for d, v in inj.items() for e in v if e.get("kb_korean")}

# FP 사전 — **인조 시기 인물만** 사용한다.
# 전체 KB(27,329명)를 쓰면 시대 밖 동명이인과 흔한 2글자 조합이 마구 걸려
# 과잉생성 페널티가 무의미해진다. 평가셋이 인조 시기이므로 그 시기로 한정하는 것이
# 조작적 정의로도 타당하다.
pm = json.load(open(DATA / "kb" / "person_master.json", encoding="utf-8"))
_by_id = {p.get("인물아이디", ""): p for p in pm}
_injo = json.load(open(DATA / "kb" / "id_lookup_injo.json", encoding="utf-8"))
KB_NAMES = set()
for pid in _injo:
    n = (_by_id.get(pid, {}).get("한글_명") or "").strip()
    if len(n) >= 2:
        KB_NAMES.add(n)
print(f"FP 사전(인조 시기 인물): {len(KB_NAMES)}개")


# 모델마다 사고 블록 태그가 다르다 — Gemma <thought>, Qwen3/DeepSeek-R1 <think>.
# 러너가 미처 못 벗긴 것이 있어도 채점 단계에서 걷어낸다. 원본 jsonl 은 건드리지 않는다.
_THINK_TAGS = ("thought", "think", "reasoning")


def clean(text):
    for t in _THINK_TAGS:
        text = re.sub(rf"<{t}>.*?</{t}>", "", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(rf"^.*?</{t}>", "", text, flags=re.DOTALL | re.IGNORECASE)  # 여는 태그 유실
        text = re.sub(rf"<{t}>.*$", "", text, flags=re.DOTALL | re.IGNORECASE)    # 닫히지 않고 잘림
    text = re.sub(r"^○\s*", "", text.strip())
    text = re.sub(r"\s*○\s*", " ", text).strip()
    text = re.sub(r"\([^\)]*[一-鿿][^\)]*\)", "", text)
    return re.sub(r"\s+", " ", text).strip()


def load(cond, base=None):
    """조건 결과 로드. base 를 주면 그 디렉터리에서 {base}/{cond}.jsonl 도 찾는다."""
    cands = [V2 / f"results300_{cond}.jsonl"]
    if base is not None:
        cands = [Path(base) / f"{cond}.jsonl", Path(base) / f"results300_{cond}.jsonl"] + cands
    out = {}
    for p in cands:
        if not p.exists():
            continue
        n_dirty = 0
        for line in open(p, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            h = r.get("hypothesis", "")
            if any(f"<{t}" in h.lower() for t in _THINK_TAGS):
                n_dirty += 1
            h = clean(h)
            if len(h) >= MIN_LEN:
                out[r["id"]] = h
        if n_dirty:
            print(f"  [{cond}] 사고 블록 잔존 {n_dirty}건 → 채점 시 제거함")
        break
    return out


LOADED = {c: load(c) for c in CONDS}
LOADED = {c: v for c, v in LOADED.items() if v}
if not LOADED:
    print("채점할 결과가 없다.")
    sys.exit(1)

from sacrebleu.metrics import BLEU, CHRF
from kiwipiepy import Kiwi

kiwi = Kiwi()
tok = lambda s: " ".join(t.form for t in kiwi.tokenize(s))


def ets(hyp_map, ids, only=None):
    """ETS-naive 와 ETS-F1 을 함께 반환.
    only: 'kb' | 'fallback' | 'loop' | 'indep' | None
    """
    hit = tot = fp = 0
    for d in ids:
        if d not in hyp_map:
            continue
        h = hyp_map[d]
        golds = []
        for hanja, k, in_kb in GOLD.get(d, []):
            if len(hanja) == 1:            # 1글자 엔티티는 부분문자열 오탐 유발 → 제외
                continue
            if only == "kb" and not in_kb:
                continue
            if only == "fallback" and in_kb:
                continue
            if only == "loop" and (d, hanja) not in INJECTED:
                continue
            if only == "indep" and (d, hanja) in INJECTED:
                continue
            golds.append(k)
        if not golds:
            continue
        gset = set(golds)
        tot += len(golds)
        hit += sum(1 for k in golds if k in h)
        # 과잉생성: 정답지에 없는 KB 인명이 번역문에 등장한 수
        fp += sum(1 for n in KB_NAMES if n not in gset and n in h)
    if tot == 0:
        return None, None, 0
    rec = hit / tot
    prec = hit / (hit + fp) if (hit + fp) else 0.0
    f1 = 2 * rec * prec / (rec + prec) if (rec + prec) else 0.0
    return rec, f1, tot


bleu_c = BLEU(tokenize="char", effective_order=True)
chrf = CHRF()
bleu_m = BLEU(tokenize="none", effective_order=True)

common = [i for i in ev["ids"] if all(i in LOADED[c] for c in LOADED)]
ets_ids = [i for i in common if i in GOLD]
print(f"조건 {list(LOADED)} · 공통 완주 {len(common)}/300 · ETS 대상 문서 {len(ets_ids)}\n")

refs = [REF[i] for i in common]
refs_m = [tok(r) for r in refs]

W = 92
print("=" * W)
print(f"{'조건':12s} {'BLEU(c)':>8} {'chrF(c)':>8} {'BLEU(m)':>8} {'chrF(m)':>8} "
      f"{'ETS':>7} {'ETS-F1':>7}   n(BLEU)/n(ETS)")
print("-" * W)
rows = {}
for c in LOADED:
    hyps = [LOADED[c][i] for i in common]
    hyps_m = [tok(h) for h in hyps]
    bc = bleu_c.corpus_score(hyps, [refs]).score
    cc = chrf.corpus_score(hyps, [refs]).score
    bm = bleu_m.corpus_score(hyps_m, [refs_m]).score
    cm = chrf.corpus_score(hyps_m, [refs_m]).score
    r, f1, n = ets(LOADED[c], ets_ids)
    rows[c] = (bc, cc, bm, cm, r, f1)
    print(f"{c:12s} {bc:8.2f} {cc:8.2f} {bm:8.2f} {cm:8.2f} "
          f"{(r or 0):7.3f} {(f1 or 0):7.3f}   {len(common)}/{n}")
print("=" * W)

if len(LOADED) > 1:
    b = rows[list(LOADED)[0]]
    print(f"\n[Δ vs {list(LOADED)[0]}]")
    for c in list(LOADED)[1:]:
        v = rows[c]
        print(f"  {c:12s} BLEU(c) {v[0]-b[0]:+6.2f} · chrF {v[1]-b[1]:+6.2f} · "
              f"ETS {(v[4] or 0)-(b[4] or 0):+.3f} · ETS-F1 {(v[5] or 0)-(b[5] or 0):+.3f}")

# ── 순환/독립 구간별 ETS ────────────────────────────────────────
print("\n" + "=" * W)
print("ETS 구간 분해 — 순환이 어디에 남아 있는지")
print("=" * W)
print(f"{'조건':12s} {'전체':>16} {'겹침(순환)':>16} {'독립(주입X)':>16} {'KB등재':>14} {'음독폴백':>14}")
print("-" * W)
for c in LOADED:
    cells = []
    for key in [None, "loop", "indep", "kb", "fallback"]:
        r, f1, n = ets(LOADED[c], ets_ids, only=key)
        cells.append(f"{(r or 0):.3f}(n={n})")
    print(f"{c:12s} " + " ".join(f"{x:>16s}" for x in cells))
print("=" * W)
print("  겹침 = 주입도 받고 채점도 되는 구간(순환 잔존)")
print("  독립 = 전문가만 태그해 주입을 못 받은 구간(모델 능력)")
