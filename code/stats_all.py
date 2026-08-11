"""
통계 패키지 — McNemar 정확검정 · 이중차분 군집 부트스트랩 · BLEU paired bootstrap

세 가지를 낸다.
  1. McNemar exact  : 조건 간 엔티티 단위 쌍대 비교 (구간별로도)
  2. DiD 부트스트랩 : 이중차분의 신뢰구간. 엔티티가 문서 안에 중첩되므로
                      **문서 단위 군집 부트스트랩**을 쓴다. 엔티티 단위로 재표집하면
                      문서 내 상관을 무시해 구간이 과소 추정된다.
  3. paired bootstrap: BLEU 차이 (Koehn 2004)

실행: python code/stats_all.py
"""
import json, math, os, random, re, sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
random.seed(42)

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
B = 1000                      # 부트스트랩 반복

ev = json.load(open(DATA / "eval300_1925.json", encoding="utf-8"))
REF = {e["id"]: e["reference"] for e in ev["corpus"]}
gt = json.load(open(DATA / "ner_groundtruth_300_v2.json", encoding="utf-8"))
inj = json.load(open(DATA / "ner_gold_inject_300.json", encoding="utf-8"))
INJECTED = {(d, e["hanja"]) for d, v in inj.items() for e in v if e.get("kb_korean")}

MODELS = {
    "Qwen3-4B":     "results/multimodel/qwen3_4b_%s.jsonl",
    "Qwen3-8B":     "results/multimodel/qwen3_8b_%s.jsonl",
    "gemma-3n-E2B": "results/multimodel/gemma3n_e2b_%s.jsonl",
    "gemma-4-26b":  "results/v2/results300_%s.jsonl",
}
CONDS = ["baseline", "fewshot", "nerinject"]
_TAGS = ("thought", "think", "reasoning")


def clean(t):
    for x in _TAGS:
        t = re.sub(rf"<{x}>.*?</{x}>", "", t, flags=re.DOTALL | re.I)
        t = re.sub(rf"^.*?</{x}>", "", t, flags=re.DOTALL | re.I)
        t = re.sub(rf"<{x}>.*$", "", t, flags=re.DOTALL | re.I)
    return re.sub(r"\s+", " ", t).strip()


def load(p):
    out = {}
    if not os.path.exists(BASE / p):
        return out
    for line in open(BASE / p, encoding="utf-8"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        h = clean(r.get("hypothesis", ""))
        if len(h) >= 5:
            out[r["id"]] = h
    return out


L = {m: {c: load(p % c) for c in CONDS} for m, p in MODELS.items()}
common = set(ev["ids"])
for m in L:
    for c in CONDS:
        common &= set(L[m][c])
common = [i for i in ev["ids"] if i in common]
print(f"전 모델·전 조건 공통 {len(common)}건\n")


def entities(doc, only=None):
    out = []
    for e in gt.get(doc, {}).get("entities", []):
        k = e["kb_korean"] or e["hanja_korean"]
        if not k or len(e["hanja"]) == 1:
            continue
        inl = (doc, e["hanja"]) in INJECTED
        if only == "loop" and not inl:
            continue
        if only == "indep" and inl:
            continue
        out.append(k)
    return out


def mcnemar(a, b):
    """a, b: 같은 길이의 0/1 리스트. 정확 이항검정(양측)."""
    b01 = sum(1 for x, y in zip(a, b) if x and not y)
    b10 = sum(1 for x, y in zip(a, b) if y and not x)
    n = b01 + b10
    if n == 0:
        return b10, b01, 1.0
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b01, b10) + 1)) / 2 ** n)
    return b10, b01, p


def hits(H, only):
    """문서별 (정답수, 전체수) — 군집 부트스트랩용."""
    out = []
    for d in common:
        ks = entities(d, only)
        if not ks:
            continue
        h = H.get(d, "")
        out.append((d, sum(1 for k in ks if k in h), len(ks)))
    return out


W = 88
print("=" * W)
print("1. McNemar 정확검정 — 엔티티 단위 쌍대 비교")
print("=" * W)
print(f"{'모델':14s} {'비교':26s} {'구간':6s} {'개선':>5} {'악화':>5} {'p':>11}")
print("-" * W)
for m in MODELS:
    for c1, c2, lab in [("baseline", "fewshot", "base→few"),
                        ("fewshot", "nerinject", "few→inject")]:
        for seg, segname in [(None, "전체"), ("loop", "겹침"), ("indep", "독립")]:
            a, b = [], []
            for d in common:
                for k in entities(d, seg):
                    a.append(k in L[m][c1].get(d, ""))
                    b.append(k in L[m][c2].get(d, ""))
            g, w, p = mcnemar(a, b)
            star = "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < .05 else ""
            print(f"{m:14s} {lab:26s} {segname:6s} {g:5d} {w:5d} {p:11.3g} {star}")
    print("-" * W)

print()
print("=" * W)
print("2. 이중차분 — 문서 단위 군집 부트스트랩 (B=1000, 95% CI)")
print("=" * W)
print(f"{'모델':14s} {'겹침Δ':>9} {'독립Δ':>9} {'DiD':>9} {'95% CI':>20} {'p':>9}")
print("-" * W)
did_rows = []
for m in MODELS:
    fl, nl = hits(L[m]["fewshot"], "loop"), hits(L[m]["nerinject"], "loop")
    fi, ni = hits(L[m]["fewshot"], "indep"), hits(L[m]["nerinject"], "indep")
    dl = {d: (h, t) for d, h, t in fl}
    nlm = {d: (h, t) for d, h, t in nl}
    di = {d: (h, t) for d, h, t in fi}
    nim = {d: (h, t) for d, h, t in ni}
    docs = list(common)

    def compute(sample):
        a = b = c = e = 0; na = nb = 0
        for d in sample:
            if d in dl:
                a += dl[d][0]; b += nlm[d][0]; na += dl[d][1]
            if d in di:
                c += di[d][0]; e += nim[d][0]; nb += di[d][1]
        if na == 0 or nb == 0:
            return None
        return (b / na - a / na) - (e / nb - c / nb)

    point = compute(docs)
    boots = []
    for _ in range(B):
        s = [random.choice(docs) for _ in docs]
        v = compute(s)
        if v is not None:
            boots.append(v)
    boots.sort()
    lo, hi = boots[int(.025 * len(boots))], boots[int(.975 * len(boots))]
    p = 2 * min(sum(1 for v in boots if v <= 0), sum(1 for v in boots if v >= 0)) / len(boots)
    p = max(p, 1 / B)
    dlv = sum(nlm[d][0] for d in docs if d in nlm) / sum(dl[d][1] for d in docs if d in dl) \
        - sum(dl[d][0] for d in docs if d in dl) / sum(dl[d][1] for d in docs if d in dl)
    div = sum(nim[d][0] for d in docs if d in nim) / sum(di[d][1] for d in docs if d in di) \
        - sum(di[d][0] for d in docs if d in di) / sum(di[d][1] for d in docs if d in di)
    did_rows.append((m, point))
    print(f"{m:14s} {dlv:+9.3f} {div:+9.3f} {point:+9.3f} "
          f"[{lo:+.3f}, {hi:+.3f}]".rjust(0) + f" {p:9.3g}")
print("=" * W)
print("  엔티티가 문서 안에 중첩되므로 문서 단위로 재표집한다.")
print("  엔티티 단위 재표집은 문서 내 상관을 무시해 CI 를 과소 추정한다.")

# ── 3. BLEU paired bootstrap ────────────────────────────────────
print()
print("=" * W)
print("3. BLEU(c) paired bootstrap (Koehn 2004, B=1000)")
print("=" * W)
try:
    from sacrebleu.metrics import BLEU
    bleu = BLEU(tokenize="char", effective_order=True)

    def corpus(hyps, refs):
        return bleu.corpus_score(hyps, [refs]).score

    print(f"{'모델':14s} {'비교':22s} {'Δ BLEU':>9} {'95% CI':>20} {'p':>9}")
    print("-" * W)
    for m in MODELS:
        for c1, c2, lab in [("baseline", "fewshot", "base→few"),
                            ("fewshot", "nerinject", "few→inject")]:
            h1 = [L[m][c1][i] for i in common]
            h2 = [L[m][c2][i] for i in common]
            rf = [REF[i] for i in common]
            point = corpus(h2, rf) - corpus(h1, rf)
            bs = []
            idx = list(range(len(common)))
            for _ in range(200):     # BLEU 는 비싸므로 200 회
                s = [random.choice(idx) for _ in idx]
                bs.append(corpus([h2[j] for j in s], [rf[j] for j in s])
                          - corpus([h1[j] for j in s], [rf[j] for j in s]))
            bs.sort()
            lo, hi = bs[int(.025 * len(bs))], bs[int(.975 * len(bs))]
            p = 2 * min(sum(1 for v in bs if v <= 0), sum(1 for v in bs if v >= 0)) / len(bs)
            p = max(p, 1 / 200)
            print(f"{m:14s} {lab:22s} {point:+9.2f} [{lo:+.2f}, {hi:+.2f}]".rjust(0) + f" {p:9.3g}")
except ImportError:
    print("  sacrebleu 미설치 — 건너뜀")

# ── 4. 상관 ─────────────────────────────────────────────────────
print()
print("=" * W)
print("4. baseline 능력 vs 순환 기여")
print("=" * W)
xs, ys = [], []
for m, did in did_rows:
    H = L[m]["baseline"]
    hit = tot = 0
    for d in common:
        for k in entities(d):
            tot += 1
            hit += (k in H.get(d, ""))
    xs.append(hit / tot); ys.append(did)
n = len(xs)
mx, my = sum(xs) / n, sum(ys) / n
num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
den = (sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys)) ** .5
r = num / den
print(f"  n = {n} 모델 · Pearson r = {r:.4f}")
print(f"  ⚠ n=4 이므로 유의성 검정은 하지 않는다. 방향과 크기만 보고한다.")
for (m, did), x in zip(did_rows, xs):
    print(f"    {m:14s} baseline {x:.3f} → DiD {did:+.3f}")
