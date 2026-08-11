"""
ETS 정답지 v2 재구축 — 엔티티 무손실 크롤링

v1(build_groundtruth.py)의 결함:
  - `if korean:` 으로 독음 해결 실패분을 조용히 버렸다 → 분모가 KB 가용성으로 사전 필터링됨
  - 원시 span을 저장하지 않았다 → 몇 개가 버려졌는지 사후 확인 불가

v2는 국편위 HTML의 idx_person span을 하나도 버리지 않고 전부 저장하고,
독음 후보(KB / hanja 음독)를 각각 별도 필드로 남긴다.

실행: paper/ 에서  python code/crawl_groundtruth_v2.py
"""
import json, os, re, sys, time, urllib.request
from pathlib import Path

import hanja as hanja_lib

sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--eval", default="eval300_1925.json", help="평가셋 파일명")
_ap.add_argument("--out", default=None, help="출력 파일명")
_A = _ap.parse_args()
EVAL_FILE = DATA / _A.eval
OUT = DATA / (_A.out or ("ner_groundtruth_unfiltered.json" if "unfiltered" in _A.eval
                         else "ner_groundtruth_300_v2.json"))

PROXY = os.environ.get("SJW_PROXY", "")
SLEEP = 0.4
RETRIES = 4

ev = json.load(open(EVAL_FILE, encoding="utf-8"))
inv = json.load(open(DATA / "kb" / "inverted_index_injo.json", encoding="utf-8"))
pm = json.load(open(DATA / "kb" / "person_master.json", encoding="utf-8"))
pm_by_id = {r.get("인물아이디", ""): r for r in pm}

handler = (urllib.request.ProxyHandler({"http": PROXY, "https": PROXY})
           if PROXY else urllib.request.ProxyHandler({}))
opener = urllib.request.build_opener(handler)
opener.addheaders = [("User-Agent", "Mozilla/5.0")]

SPAN_RE = re.compile(
    r'<span[^>]*class="[^"]*idx_person[^"]*"[^>]*>([^<]+)</span>'
)


def fetch_spans(doc_id):
    """국편위 SJW 페이지에서 idx_person span을 원본 그대로 반환. 실패 시 None."""
    url = f"https://sjw.history.go.kr/id/{doc_id}"
    for attempt in range(RETRIES):
        try:
            resp = opener.open(url, timeout=25)
            html = resp.read().decode("utf-8", errors="replace")
            return SPAN_RE.findall(html)
        except Exception as e:
            if attempt < RETRIES - 1:
                time.sleep(2 ** attempt)
            else:
                print(f"  [실패] {doc_id}: {e}", flush=True)
                return None


def kb_lookup(hanja_str):
    """KB 조회. 없으면 None."""
    pids = inv.get(hanja_str, [])
    if pids:
        return pm_by_id.get(pids[0], {}).get("한글_명") or None
    return None


def lib_reading(hanja_str):
    """hanja 라이브러리 음독. 변환 실패 시 None."""
    r = hanja_lib.translate(hanja_str, "substitution")
    return r if r and r != hanja_str else None


# 이어받기
gt = {}
if OUT.exists():
    gt = json.load(open(OUT, encoding="utf-8"))
    print(f"기존 로드: {len(gt)}개")

ids = ev["ids"]
print(f"총 {len(ids)}개 처리 (프록시: {'사용' if PROXY else '직접 접속'})\n")

failed = []
for i, doc_id in enumerate(ids, 1):
    if doc_id in gt:
        continue

    spans = fetch_spans(doc_id)
    if spans is None:
        failed.append(doc_id)
        continue

    entities, seen = [], set()
    for raw in spans:
        h = raw.strip()
        if not h or h in seen:
            continue
        seen.add(h)
        kb = kb_lookup(h)
        entities.append({
            "hanja": h,
            "kb_korean": kb,
            "hanja_korean": lib_reading(h),
            "in_kb": bool(inv.get(h)),
            "ref_korean": None,          # STEP 4에서 채움
        })

    gt[doc_id] = {"raw_spans": spans, "entities": entities}

    if i % 25 == 0:
        print(f"  {i}/{len(ids)} | 누적 엔티티 {sum(len(v['entities']) for v in gt.values())}", flush=True)
        json.dump(gt, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    time.sleep(SLEEP)

json.dump(gt, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# ── v1 대비 diff ────────────────────────────────────────────────
v1 = json.load(open(DATA / "ner_groundtruth_300.json", encoding="utf-8")) if _A.eval == "eval300_1925.json" else {}
v1_pairs = {(d, h) for d, v in v1.items() for _, h, _ in v}
v2_pairs = {(d, e["hanja"]) for d, v in gt.items() for e in v["entities"]}

v2_total = sum(len(v["entities"]) for v in gt.values())
dropped = v2_pairs - v1_pairs          # v1이 버린 것
vanished = v1_pairs - v2_pairs         # v1에만 있음 = 사이트 변경 신호

no_kb = [e for v in gt.values() for e in v["entities"] if not e["in_kb"]]
no_answer = [e for v in gt.values() for e in v["entities"]
             if not e["kb_korean"] and not e["hanja_korean"]]

W = 66
print("\n" + "=" * W)
print("v1 대비 diff")
print("=" * W)
print(f"  v2 총 엔티티          : {v2_total}")
print(f"  v1 총 엔티티          : {len(v1_pairs)}  (공표값 527)")
print(f"  ▶ v1이 드롭한 엔티티  : {len(dropped)}")
print(f"  ▶ v1에만 있던 엔티티  : {len(vanished)}  (0이 아니면 사이트 변경)")
print(f"  엔티티 보유 문서      : {sum(1 for v in gt.values() if v['entities'])}/{len(gt)}")
print("-" * W)
print(f"  KB 등재               : {v2_total - len(no_kb)}")
print(f"  KB 미등재             : {len(no_kb)}")
print(f"  ▶ KB-정답부재         : {len(no_answer)}  (KB·hanja 둘 다 실패 → ETS-KB 분모 제외)")
print("=" * W)

if dropped:
    print("\nv1이 드롭했던 엔티티 (최대 30개):")
    for d, h in sorted(dropped)[:30]:
        e = next(x for x in gt[d]["entities"] if x["hanja"] == h)
        print(f"  {d}  {h}  kb={e['kb_korean']}  hanja={e['hanja_korean']}")
if vanished:
    print("\n⚠ v1에만 있던 엔티티 (사이트 변경 가능성):")
    for d, h in sorted(vanished)[:30]:
        print(f"  {d}  {h}")
if failed:
    print(f"\n⚠ 크롤링 실패 {len(failed)}건 — 재실행하면 이어받는다:")
    for d in failed:
        print(f"  {d}")

print(f"\n저장: {OUT}")
