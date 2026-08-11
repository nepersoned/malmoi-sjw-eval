"""
ETS-REF 정답지 구축 — 분모 고정 출처 스왑 (실험 E3)

설계 원칙: **분모(엔티티 집합)를 고정하고 정답 독음의 출처만 교체한다.**

  ETS-KB  : 분모 = 전문가 태그 엔티티, 정답 독음 = KB / hanja 라이브러리 (주입 소스와 동일)
  ETS-REF : 분모 = 동일,               정답 독음 = 국역문에 실제로 쓰인 표기 (순환 없음)

두 값의 차이가 순수한 순환 부풀림이다. 분모가 달라지면 순환성 차이인지 집합 차이인지
분리할 수 없으므로 분모는 절대 건드리지 않는다.

한국어 NER 모델은 쓰지 않는다 — 현대어로 학습된 모델은 조선 인명과 관직명을 구분하지
못해 노이즈가 정답지에 유입된다. 순환을 없애려다 오염을 넣는 꼴이 된다.

실행: paper/ 에서  python code/build_ets_ref.py
산출: data/ets_ref_300.json            (자동 확정분)
      notebooks/review/ets_ref_review.csv (사람이 볼 것만)
"""
import csv, json, re, sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
REVIEW = BASE / "notebooks" / "review"
REVIEW.mkdir(parents=True, exist_ok=True)

import hanja as HJ

ev = json.load(open(DATA / "eval300_1925.json", encoding="utf-8"))
REF = {e["id"]: e["reference"] for e in ev["corpus"]}
gt = json.load(open(DATA / "ner_groundtruth_300_v2.json", encoding="utf-8"))

# 성씨 독음 예외 — hanja 라이브러리가 일반 독음을 주는 대표 사례
SURNAME_FIX = {
    "금": "김",   # 金
    "침": "심",   # 沈
    "리": "이",   # 李
    "로": "노",   # 盧
    "라": "나",   # 羅
    "량": "양",   # 梁
    "룡": "용",   # 龍
    "류": "유",   # 柳 (표기 관행에 따라 둘 다 쓰임)
    "녕": "영",
    "렴": "염",
}
# 관작 접미 — 태그가 관작을 포함할 때 뒤쪽 실제 인명만 떼어내기 위한 단서
TITLE_TAIL = ["府院君", "君", "大君", "都督", "軍門", "公", "候", "伯"]


def readings(hanja_s, kb, hj):
    """이 엔티티에 대해 시도해볼 한글 독음 후보들."""
    out = []
    for v in (kb, hj):
        if v:
            out.append(v)
    # 성씨 예외 교정본
    for v in list(out):
        if v and v[0] in SURNAME_FIX:
            out.append(SURNAME_FIX[v[0]] + v[1:])
    # 관작이 붙은 태그면 뒤쪽 2~3자만 인명으로 보고 재변환
    for tail in TITLE_TAIL:
        if tail in hanja_s:
            name = hanja_s.split(tail)[-1].strip("臣 ,.")
            if 2 <= len(name) <= 3:
                r = HJ.translate(name, "substitution")
                if r and r != name:
                    out.append(r)
                    if r[0] in SURNAME_FIX:
                        out.append(SURNAME_FIX[r[0]] + r[1:])
    # 문장부호가 섞인 태그
    clean = re.sub(r"[^一-鿿]", "", hanja_s)
    if clean and clean != hanja_s:
        r = HJ.translate(clean, "substitution")
        if r and r != clean:
            out.append(r)
    seen, uniq = set(), []
    for v in out:
        if v and v not in seen:
            seen.add(v)
            uniq.append(v)
    return uniq


def anchored(ref, surname, n):
    """국역문에서 성씨로 시작하고 길이가 n인 한글 덩어리 후보."""
    out = []
    for i, ch in enumerate(ref):
        if ch == surname:
            chunk = ref[i:i + n]
            if len(chunk) == n and re.fullmatch(r"[가-힣]+", chunk):
                out.append(chunk)
    return sorted(set(out))


auto, review = {}, []
n_ent = n_auto = n_skip1 = 0

for doc, v in gt.items():
    ref = REF.get(doc, "")
    for e in v["entities"]:
        hanja_s = e["hanja"]
        kb, hj = e.get("kb_korean"), e.get("hanja_korean")
        base = kb or hj
        if not base:
            continue
        n_ent += 1
        if len(hanja_s) == 1:          # 1글자 태그는 채점에서 제외 대상
            n_skip1 += 1
            continue

        cands = readings(hanja_s, kb, hj)
        found = next((c for c in cands if c in ref), None)
        if found:
            auto.setdefault(doc, {})[hanja_s] = found
            n_auto += 1
            continue

        # 자동 확정 실패 → 사람 검수. 성씨 앵커로 후보를 좁혀 제시한다.
        anchors = []
        for c in cands[:3]:
            anchors += anchored(ref, c[0], len(c))
        review.append({
            "doc": doc,
            "hanja": hanja_s,
            "kb_korean": kb or "",
            "hanja_korean": hj or "",
            "injected": base,                       # 실제로 주입/채점에 쓰인 값
            "candidates": " | ".join(cands),
            "ref_anchors": " | ".join(sorted(set(anchors))[:6]),
            "reference": ref[:200],
            # ↓ 검수자가 채울 칸
            "ref_korean": "",                       # 국역문에 실제로 쓰인 표기
            "category": "",                         # 오독주입 / 표기변이 / REF부재 / 판단불가
        })

json.dump(auto, open(DATA / "ets_ref_300.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)

cols = ["doc", "hanja", "kb_korean", "hanja_korean", "injected",
        "candidates", "ref_anchors", "reference", "ref_korean", "category"]
for name in ("ets_ref_review.csv", "ets_ref_reviewer_A.csv", "ets_ref_reviewer_B.csv"):
    with open(REVIEW / name, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(review)

W = 62
print("=" * W)
print("ETS-REF 정답지 구축")
print("=" * W)
print(f"  대상 엔티티 (독음 있음)   {n_ent}")
print(f"  1글자 태그 (채점 제외)    {n_skip1}")
print(f"  ▶ 자동 확정              {n_auto}  ({n_auto/(n_ent-n_skip1)*100:.1f}%)")
print(f"  ▶ 사람 검수 필요          {len(review)}")
print("=" * W)

cat = {}
for r in review:
    inj = r["injected"]
    if inj and inj[0] in SURNAME_FIX:
        k = "성씨 오독 의심"
    elif any(t in r["hanja"] for t in TITLE_TAIL):
        k = "관작 포함 태그"
    elif not re.fullmatch(r"[一-鿿]+", r["hanja"]):
        k = "문장부호 혼입"
    else:
        k = "기타(표기 변이 등)"
    cat[k] = cat.get(k, 0) + 1
print("\n검수 대상 사전 분류:")
for k, n in sorted(cat.items(), key=lambda x: -x[1]):
    print(f"  {k:16s} {n:3d}")

print(f"\n저장:")
print(f"  자동 확정 : {DATA / 'ets_ref_300.json'}")
print(f"  검수 CSV  : {REVIEW / 'ets_ref_review.csv'} (+ reviewer_A/B 사본)")
print("\n검수 방법:")
print("  1. reviewer_A.csv, reviewer_B.csv 를 두 사람이 **독립적으로** 채운다")
print("  2. ref_korean = 국역문에 실제로 쓰인 한글 표기 (없으면 비움)")
print("  3. category  = 오독주입 / 표기변이 / REF부재 / 판단불가")
print("  4. 노트북 04 가 두 파일을 읽어 Cohen's κ 와 ETS-REF 를 계산한다")
