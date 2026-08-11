"""
모델별 3조건 채점 + 이중차분 — 순환 부풀림의 모델 의존성 (실험 E4)

핵심 지표는 단일 수치가 아니라 **이중차분**이다.

    순환 기여 = [NERinject(겹침) − few-shot(겹침)] − [NERinject(독립) − few-shot(독립)]

  겹침 : 주입도 받고 채점도 되는 구간 → 향상에 순환이 섞인다
  독립 : 전문가만 태그해 주입을 못 받은 구간 → 순수 모델 능력

few-shot 을 기준선으로 쓰는 이유는 baseline 대비로 재면 문체 유도 효과가
섞여 들어가기 때문이다. NERinject 프롬프트는 few-shot 예시를 그대로 포함한다.

실행:
    python code/score_model.py                       # results/v2 (gemma-4-26b)
    python code/score_model.py qwen3_8b              # results/multimodel/qwen3_8b_*
    python code/score_model.py qwen3_8b glm4_9b ...  # 여러 모델 비교표
"""
import json, re, sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
V2 = BASE / "results" / "v2"
MM = BASE / "results" / "multimodel"
MIN_LEN = 5
CONDS = ["baseline", "fewshot", "nerinject"]

ev = json.load(open(DATA / "eval300_1925.json", encoding="utf-8"))
REF = {e["id"]: e["reference"] for e in ev["corpus"]}

gt = json.load(open(DATA / "ner_groundtruth_300_v2.json", encoding="utf-8"))
inj = json.load(open(DATA / "ner_gold_inject_300.json", encoding="utf-8"))
INJECTED = {(d, e["hanja"]) for d, v in inj.items() for e in v if e.get("kb_korean")}

_TAGS = ("thought", "think", "reasoning")


def clean(t):
    for x in _TAGS:
        t = re.sub(rf"<{x}>.*?</{x}>", "", t, flags=re.DOTALL | re.I)
        t = re.sub(rf"^.*?</{x}>", "", t, flags=re.DOTALL | re.I)
        t = re.sub(rf"<{x}>.*$", "", t, flags=re.DOTALL | re.I)
    t = re.sub(r"^○\s*", "", t.strip())
    t = re.sub(r"\s*○\s*", " ", t).strip()
    t = re.sub(r"\([^\)]*[一-鿿][^\)]*\)", "", t)
    return re.sub(r"\s+", " ", t).strip()


def load(model, cond):
    cands = ([MM / f"{model}_{cond}.jsonl"] if model
             else [V2 / f"results300_{cond}.jsonl"])
    out = {}
    for p in cands:
        if not p.exists():
            continue
        for line in open(p, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            h = clean(r.get("hypothesis", ""))
            if len(h) >= MIN_LEN:
                out[r["id"]] = h
    return out


def ets(H, ids, only=None):
    """구간별 ETS. only: None | 'loop'(겹침) | 'indep'(독립)"""
    hit = tot = 0
    for d in ids:
        h = H.get(d)
        if h is None:
            continue
        for e in gt.get(d, {}).get("entities", []):
            k = e["kb_korean"] or e["hanja_korean"]
            if not k or len(e["hanja"]) == 1:
                continue
            inl = (d, e["hanja"]) in INJECTED
            if only == "loop" and not inl:
                continue
            if only == "indep" and inl:
                continue
            tot += 1
            hit += (k in h)
    return (hit / tot if tot else 0.0), tot


def report(model):
    name = model or "gemma-4-26b (본실험)"
    L = {c: load(model, c) for c in CONDS}
    common = [i for i in ev["ids"] if all(i in L[c] for c in CONDS)]
    if not common:
        print(f"\n[{name}] 결과 없음 — 건너뜀")
        return None

    W = 78
    print("\n" + "=" * W)
    print(f"{name}   (3조건 공통 완주 {len(common)}/300)")
    print("=" * W)

    from sacrebleu.metrics import BLEU, CHRF
    bleu = BLEU(tokenize="char", effective_order=True)
    chrf = CHRF()
    refs = [REF[i] for i in common]

    print(f"{'조건':11s} {'BLEU(c)':>8} {'chrF':>7} {'ETS':>7} {'겹침':>8} {'독립':>8}")
    print("-" * W)
    R = {}
    for c in CONDS:
        hyps = [L[c][i] for i in common]
        b = bleu.corpus_score(hyps, [refs]).score
        f = chrf.corpus_score(hyps, [refs]).score
        a, na = ets(L[c], common)
        lp, nl = ets(L[c], common, "loop")
        ip, ni = ets(L[c], common, "indep")
        R[c] = dict(bleu=b, chrf=f, ets=a, loop=lp, indep=ip)
        print(f"{c:11s} {b:8.2f} {f:7.2f} {a:7.3f} {lp:8.3f} {ip:8.3f}")
    print("-" * W)
    print(f"{'':11s} {'':8s} {'':7s} {'':7s} {f'n={nl}':>8} {f'n={ni}':>8}")

    d_loop = R["nerinject"]["loop"] - R["fewshot"]["loop"]
    d_indep = R["nerinject"]["indep"] - R["fewshot"]["indep"]
    did = d_loop - d_indep
    print("\n[이중차분]  few-shot → NERinject")
    print(f"  겹침 구간 상승 (주입 받음)   {d_loop:+.3f}")
    print(f"  독립 구간 상승 (주입 없음)   {d_indep:+.3f}")
    print(f"  ▶ 차이 = 순환 기여          {did:+.3f}")
    print(f"  baseline ETS (모델 능력)     {R['baseline']['ets']:.3f}")
    return dict(model=name, baseline=R["baseline"]["ets"],
                d_loop=d_loop, d_indep=d_indep, did=did,
                bleu_base=R["baseline"]["bleu"], n=len(common))


models = sys.argv[1:] or [None]
rows = [r for r in (report(m) for m in models) if r]

if len(rows) > 1:
    W = 84
    print("\n" + "=" * W)
    print("모델 간 비교 — 약한 모델일수록 순환 기여가 큰가")
    print("=" * W)
    print(f"{'모델':22s} {'BLEU(c)':>8} {'baseline ETS':>13} {'겹침Δ':>8} {'독립Δ':>8} {'순환기여':>9}")
    print("-" * W)
    for r in sorted(rows, key=lambda x: x["baseline"]):
        print(f"{r['model'][:22]:22s} {r['bleu_base']:8.2f} {r['baseline']:13.3f} "
              f"{r['d_loop']:+8.3f} {r['d_indep']:+8.3f} {r['did']:+9.3f}")
    print("=" * W)
    print("  가설: baseline ETS 가 낮을수록 순환 기여가 크다")
    print("        (약한 모델은 스스로 정독을 못 내 주입 문자열을 복창한다)")
