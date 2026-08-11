"""
주입용 정답지 복원 — SillokBERT-NER 파이프라인

v1은 정답지를 두 갈래로 만들었다.
  ① 주입용 : SillokBERT-NER 이 원문에서 추출한 인명 + KB 매핑   (배포 시 실제로 가질 수 있는 것)
  ② 채점용 : 국사편찬위 전문가 인명 태그 + KB 매핑              (독립 정답지)

두 스크립트가 같은 파일명(ner_groundtruth_300.json)에 써서 ①이 ②에 덮어써졌고,
그 결과 주입용 정답지가 유실됐다. 이 스크립트가 ①을 복원한다.

**왜 분리해야 하는가**: 실배포 환경의 아카이브는 전문가 인명 태그를 갖고 있지 않다.
태그가 있다면 애초에 번역 보조가 필요 없다. 따라서 주입은 NER 모델 출력으로 하고,
채점은 전문가 태그로 해야 평가가 독립적이다. 둘을 같은 자원으로 하면 완전 순환이 된다.

실행: paper/ 에서  python code/build_ner_gold.py
"""
import json, sys, time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--eval", default="eval300_1925.json")
_A = _ap.parse_args()
EVAL_FILE = DATA / _A.eval
OUT = DATA / ("ner_gold_inject_unfiltered.json" if "unfiltered" in _A.eval
              else "ner_gold_inject_300.json")

MODEL = "ddokbaro/SillokBert-NER"
MAXLEN = 512          # v1 과 동일하게 원문 앞 512자만 사용

ev = json.load(open(EVAL_FILE, encoding="utf-8"))
corpus = {e["id"]: e for e in ev["corpus"]}

# ── 한자 → 한글 매핑 (v1 build_ner_groundtruth_300.py 와 동일 구성) ──
pm_list = json.load(open(DATA / "kb" / "person_master.json", encoding="utf-8"))
hanja_map = {}
for p in pm_list:
    h = (p.get("한자_명") or "").strip().lstrip("﻿")
    k = (p.get("한글_명") or "").strip()
    if h and k:
        hanja_map[h] = k
inv = json.load(open(DATA / "kb" / "inverted_index_injo.json", encoding="utf-8"))
pm_by_id = {p.get("인물아이디", ""): p for p in pm_list}
for key, ids in inv.items():
    if key not in hanja_map and ids:
        k = pm_by_id.get(ids[0], {}).get("한글_명", "")
        if k:
            hanja_map[key] = k
print(f"한자→한글 매핑: {len(hanja_map)}개")

# ── 이어받기 ──────────────────────────────────────────────────
gold = {}
if OUT.exists():
    gold = json.load(open(OUT, encoding="utf-8"))
    print(f"기존 로드: {len(gold)}개")

todo = [i for i in ev["ids"] if i not in gold]
print(f"NER 필요: {len(todo)}건")

if todo:
    from transformers import pipeline
    print(f"{MODEL} 로딩 (CPU)...")
    ner = pipeline("token-classification", model=MODEL,
                   aggregation_strategy="simple", device=-1)

    t0 = time.time()
    for n, eid in enumerate(todo, 1):
        text = corpus[eid]["original"][:MAXLEN]
        try:
            ents = ner(text)
        except Exception as e:
            print(f"  [실패] {eid}: {e}")
            ents = []

        out, seen = [], set()
        for e in ents:
            tag = e.get("entity_group", "")
            hanja = str(e.get("word", "")).strip().replace(" ", "")
            if not hanja or (tag, hanja) in seen:
                continue
            seen.add((tag, hanja))
            out.append({
                "hanja": hanja,
                "tag": tag,
                "score": round(float(e.get("score", 0)), 4),
                "kb_korean": hanja_map.get(hanja),
            })
        gold[eid] = out

        if n % 25 == 0:
            print(f"  {n}/{len(todo)} · {(time.time()-t0)/60:.1f}분", flush=True)
            json.dump(gold, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

json.dump(gold, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# ── 요약 및 채점용 정답지와의 겹침 ─────────────────────────────
tot = sum(len(v) for v in gold.values())
mapped = sum(1 for v in gold.values() for e in v if e["kb_korean"])
docs = sum(1 for v in gold.values() if v)
print(f"\n주입용 정답지: 문서 {docs}/{len(gold)} · 엔티티 {tot} · KB 매핑 성공 {mapped}")

sjw_path = DATA / ("ner_groundtruth_unfiltered.json" if "unfiltered" in _A.eval else "ner_groundtruth_300_v2.json")
if sjw_path.exists():
    sjw = json.load(open(sjw_path, encoding="utf-8"))
    A = {(d, e["hanja"]) for d, v in gold.items() for e in v if e["kb_korean"]}
    B = {(d, e["hanja"]) for d, v in sjw.items() for e in v["entities"]
         if (e["kb_korean"] or e["hanja_korean"])}
    W = 62
    print("\n" + "=" * W)
    print("주입 집합(NER) vs 채점 집합(전문가 태그)")
    print("=" * W)
    print(f"  주입 집합            {len(A)}")
    print(f"  채점 집합            {len(B)}")
    print(f"  ▶ 겹침 (잔존 순환)   {len(A & B)}  = 채점 집합의 {len(A&B)/len(B)*100:.1f}%")
    print(f"  ▶ 채점 전용 (독립)   {len(B - A)}  = 채점 집합의 {len(B-A)/len(B)*100:.1f}%")
    print(f"    주입만 (미채점)    {len(A - B)}")
    print("=" * W)
    print("  '겹침'은 주입도 받고 채점도 되는 구간 — 순환이 남는 곳.")
    print("  '채점 전용'은 주입 없이 모델 능력만으로 맞혀야 하는 구간 — 완전 독립.")
print(f"\n저장: {OUT}")
