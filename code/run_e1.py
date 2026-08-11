"""
E1 — 4조건 전량 재실행 (300건 × 4조건)

배치 동질성을 위해 NERinject만이 아니라 4조건 전부를 오늘의 Gemma로 다시 돌린다.
줄마다 호출 시각·모델·재시도 횟수를 기록해 사후 배치 감사가 가능하게 한다.

실행: paper/ 에서  python code/run_e1.py [조건명 ...]
      조건 생략 시 baseline fewshot nerinject 순서로 전부 실행.
      NERfix 는 규칙 기반이라 별도(postprocess)로 처리한다.
"""
import asyncio, json, os, re, sys, time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
OUT_DIR = BASE / "results" / "v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(BASE / ".env")
API_KEYS = [k.strip() for k in os.environ.get("GEMMA_API_KEY", "").split(",") if k.strip()]
assert API_KEYS, "GEMMA_API_KEY 가 비어 있다"

MODEL = "gemma-4-26b-a4b-it"
TIMEOUT = 180.0
MAX_CONCURRENT = 5
RETRIES = 4

MARKER = "위 문체로 다음 한문을 현대 한국어로 번역하세요. 번역문만 출력하세요:"

clients = [AsyncOpenAI(api_key=k,
                       base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                       timeout=TIMEOUT) for k in API_KEYS]

ev = json.load(open(DATA / "eval300_1925.json", encoding="utf-8"))
corpus = {e["id"]: e for e in ev["corpus"]}
cfg = json.load(open(DATA / "fewshot_config.json", encoding="utf-8"))
TEMPLATE, EXAMPLES = cfg["prompt_template"], cfg["fewshot_examples"]

# ── 주입 소스 ────────────────────────────────────────────────────
# 주입은 반드시 **SillokBERT-NER 출력 + KB**(ner_gold_inject_300.json)에서 한다.
# 채점용 전문가 태그(ner_groundtruth_300_v2.json)로 주입하면 주입=채점이 되어
# 완전 순환이 되고, ETS 가 "번역 품질"이 아니라 "지시 복창률"을 재게 된다.
#
# 실배포 관점에서도 이쪽이 옳다 — 아카이브는 전문가 인명 태그를 갖고 있지 않다.
# 태그가 있다면 애초에 번역 보조가 필요 없다. 실제로 가진 것은 NER 출력과 KB 뿐이다.
inject_path = DATA / "ner_gold_inject_300.json"
assert inject_path.exists(), (
    "주입용 정답지가 없다. 먼저 python code/build_ner_gold.py 를 실행할 것. "
    "채점용 전문가 태그로 주입하면 안 된다."
)
raw = json.load(open(inject_path, encoding="utf-8"))
GT = {d: [(e["hanja"], e["kb_korean"]) for e in v if e.get("kb_korean")]
      for d, v in raw.items()}
_n = sum(len(v) for v in GT.values())
print(f"주입 소스: SillokBERT-NER + KB · 엔티티 {_n}개 / 문서 {sum(1 for v in GT.values() if v)}건")


def strip_out(t):
    t = re.sub(r"<thought>.*?</thought>", "", t, flags=re.DOTALL)
    t = re.sub(r"^○\s*", "", t.strip())
    t = re.sub(r"\s*○\s*", " ", t).strip()
    t = re.sub(r"\([^\)]*[一-鿿][^\)]*\)", "", t)
    return re.sub(r"\s+", " ", t).strip()


def build_prompt(cond, entry):
    text = entry["original"]
    if cond == "baseline":
        return f"다음 한문을 현대 한국어로 번역하세요. 번역문만 출력하세요:\n\n{text}"
    base = TEMPLATE.format(examples="\n".join(f"- {e}" for e in EXAMPLES), text=text)
    if cond == "fewshot":
        return base
    ents = GT.get(entry["id"], [])
    if not ents:
        return base
    block = "[등장 인물 — 반드시 아래 한글명 그대로 사용]\n"
    block += "\n".join(f"  · {h} → {k}" for h, k in ents)
    assert MARKER in base, "프롬프트 템플릿의 주입 앵커가 바뀌었다 — 확인 필요"
    return base.replace(MARKER, block + "\n" + MARKER)


async def one(sem, cond, entry, kidx):
    prompt = build_prompt(cond, entry)
    async with sem:
        t0 = time.time()
        for a in range(RETRIES):
            try:
                r = await clients[(kidx + a) % len(clients)].chat.completions.create(
                    model=MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=8192, temperature=0.0)
                ch = r.choices[0]
                raw = ch.message.content or ""
                hyp = strip_out(raw)
                row = {"id": entry["id"], "reference": entry["reference"],
                       "hypothesis": hyp,
                       "condition": cond, "model": MODEL,
                       "ts_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       "attempts": a + 1, "elapsed_sec": round(time.time() - t0, 1),
                       "prompt_chars": len(prompt),
                       "finish_reason": ch.finish_reason, "raw_chars": len(raw)}
                # 사고 과정만 내고 잘린 경우 — 원문을 보존해 사후 진단이 가능하게 한다
                if len(hyp) < 5:
                    row["raw"] = raw
                return row
            except Exception as e:
                msg = str(e)
                if a == RETRIES - 1:
                    return {"id": entry["id"], "condition": cond, "error": msg[:300],
                            "ts_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "attempts": a + 1}
                await asyncio.sleep(2 ** (a + 2) if ("429" in msg or "quota" in msg.lower()) else 2 ** a)


async def run(cond):
    out = OUT_DIR / f"results300_{cond}.jsonl"
    done = set()
    if out.exists():
        for line in open(out, encoding="utf-8"):
            try:
                r = json.loads(line)
                if "hypothesis" in r:
                    done.add(r["id"])
            except Exception:
                pass
    todo = [corpus[i] for i in ev["ids"] if i not in done]
    print(f"\n[{cond}] 완료 {len(done)}/300 · 남은 {len(todo)}건")
    if not todo:
        return
    sem = asyncio.Semaphore(MAX_CONCURRENT)
    f = open(out, "a", encoding="utf-8")
    n_err = 0
    t0 = time.time()
    tasks = [one(sem, cond, e, i % len(clients)) for i, e in enumerate(todo)]
    for k, fut in enumerate(asyncio.as_completed(tasks), 1):
        r = await fut
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        if "error" in r:
            n_err += 1
        if k % 25 == 0:
            print(f"  {cond} {k}/{len(todo)} · 실패 {n_err} · {(time.time()-t0)/60:.1f}분", flush=True)
    f.close()
    print(f"[{cond}] 완료. 실패 {n_err}건 · {(time.time()-t0)/60:.1f}분")


async def main():
    conds = sys.argv[1:] or ["baseline", "fewshot", "nerinject"]
    for c in conds:
        await run(c)
    print("\n=== 최종 ===")
    for c in conds:
        p = OUT_DIR / f"results300_{c}.jsonl"
        ok = sum(1 for l in open(p, encoding="utf-8") if "hypothesis" in l) if p.exists() else 0
        print(f"  {c:12s} {ok}/300")


if __name__ == "__main__":
    asyncio.run(main())
