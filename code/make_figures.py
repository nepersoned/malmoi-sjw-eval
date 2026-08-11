"""
그림 F1~F3 생성 — 저널 투고용 벡터(SVG)

인쇄를 전제하므로 색에 의존하지 않는다. 구분은 형태·해칭·선종류로 하고,
색은 보조 강조로만 쓴다(흑백 출력에서도 판독 가능해야 한다).

F1  한자 다독음 — 순환이 틀린 답을 인증하는 경로   (§1-1)
F2  두 파이프라인의 자원 흐름                      (§3-1)
F3  기저 성능 대 순환 기여의 회귀                  (§5-2)

실행: paper/ 에서  python code/make_figures.py
"""
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "figures"
OUT.mkdir(exist_ok=True)

# 본문 §5-2 · §5-3 표에서 그대로 옮긴 값 (공통 240문서 기준)
MODELS = [
    # 표시명,        기저 ETS, 순환 기여, 천장
    ("Qwen3-4B",      0.133, 0.722, 0.910),
    ("Qwen3-8B",      0.374, 0.681, 0.959),
    ("gemma-3n-E2B",  0.515, 0.415, 0.980),
    ("gemma-4-26b",   0.723, 0.294, 0.996),
]

FONT = "Charter, Georgia, 'Times New Roman', serif"
MONO = "'DejaVu Sans Mono', 'Courier New', monospace"

HEAD = ('<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        'viewBox="0 0 {w} {h}" font-family="{f}">\n'
        '<rect width="{w}" height="{h}" fill="#ffffff"/>\n')


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ══════════════════════════════════════════════════════════════════
# F1 — 순환이 틀린 답을 인증하는 경로
# ══════════════════════════════════════════════════════════════════
def fig1():
    W, H = 760, 400
    s = HEAD.format(w=W, h=H, f=FONT)
    s += f'<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" ' \
         f'markerWidth="7" markerHeight="7" orient="auto-start-reverse">' \
         f'<path d="M0,0 L10,5 L0,10 z" fill="#222"/></marker>' \
         f'<marker id="ax" viewBox="0 0 10 10" refX="9" refY="5" ' \
         f'markerWidth="7" markerHeight="7" orient="auto-start-reverse">' \
         f'<path d="M0,0 L10,5 L0,10 z" fill="#b00"/></marker></defs>\n'

    def box(x, y, w, h, title, body, dash=False, accent="#222"):
        d = ' stroke-dasharray="5 3"' if dash else ""
        o = (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="#fff" '
             f'stroke="{accent}" stroke-width="1.3"{d}/>\n')
        o += (f'<text x="{x+11}" y="{y+20}" font-size="12.5" font-weight="bold" '
              f'fill="{accent}">{esc(title)}</text>\n')
        for i, ln in enumerate(body):
            o += (f'<text x="{x+11}" y="{y+40+i*17}" font-size="12.5" '
                  f'font-family="{MONO}" fill="#222">{esc(ln)}</text>\n')
        return o

    s += f'<text x="20" y="26" font-size="13.5" font-weight="bold">' \
         f'Figure 1. A wrong reading is injected, then certified by a gold built ' \
         f'from the same library.</text>\n'

    s += box(20, 48, 720, 52, "Source (Seungjeongwon Ilgi, 1625)",
             ["○ 右相沈悅四度呈辭。答曰, 安心調理。"])

    # 좌: hanja 라이브러리
    s += box(20, 124, 200, 96, "hanja library",
             ["沈 → 침  (“to sink”)", "※ surname reading", "  is 심 (Sim)"],
             accent="#b00")

    # 중: 주입
    s += box(268, 124, 224, 96, "Injected into prompt",
             ["沈悅 → 침열", "“use exactly this”"], accent="#b00")

    # 우: 채점 정답지
    s += box(540, 124, 200, 96, "Gold (same library)",
             ["沈悅 → 침열", "← identical string"], accent="#b00")

    s += ('<line x1="220" y1="172" x2="262" y2="172" stroke="#b00" stroke-width="1.4" '
          'marker-end="url(#ax)"/>\n')
    s += ('<line x1="492" y1="172" x2="534" y2="172" stroke="#b00" stroke-width="1.4" '
          'marker-end="url(#ax)"/>\n')
    s += ('<line x1="380" y1="100" x2="380" y2="120" stroke="#222" stroke-width="1.2" '
          'marker-end="url(#a)"/>\n')

    # 출력 + 판정
    s += box(268, 250, 224, 62, "Model output",
             ["… 침열이 정사를 …"])
    s += ('<line x1="380" y1="220" x2="380" y2="246" stroke="#222" stroke-width="1.2" '
          'marker-end="url(#a)"/>\n')

    s += box(540, 250, 200, 62, "Scored", ["침열 ∈ output", "→ CORRECT"],
             accent="#b00")
    s += ('<line x1="492" y1="281" x2="534" y2="281" stroke="#b00" stroke-width="1.4" '
          'marker-end="url(#ax)"/>\n')

    s += box(20, 250, 224, 62, "Human translation",
             ["우상 심열이 …", "→ 심열 (Sim-yeol)"])
    s += ('<line x1="244" y1="281" x2="262" y2="281" stroke="#222" stroke-width="1.2" '
          'stroke-dasharray="4 3"/>\n')

    s += (f'<text x="20" y="342" font-size="12.5" fill="#b00" font-weight="bold">'
          f'The loop (red) never leaves the library, so the error is invisible to it.</text>\n')
    s += (f'<text x="20" y="362" font-size="12.5" fill="#222">'
          f'Only the comparison against the human translation (dashed) exposes '
          f'침열 as a name that does not exist.</text>\n')
    s += (f'<text x="20" y="384" font-size="11.5" fill="#555" font-style="italic">'
          f'金 behaves the same way: read as “geum” (metal) rather than Kim, '
          f'the most common Korean surname.</text>\n')
    return s + "</svg>\n"


# ══════════════════════════════════════════════════════════════════
# F2 — 두 파이프라인의 자원 흐름
# ══════════════════════════════════════════════════════════════════
def fig2():
    W, H = 780, 500
    s = HEAD.format(w=W, h=H, f=FONT)
    s += ('<defs><marker id="b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
          'markerHeight="7" orient="auto-start-reverse">'
          '<path d="M0,0 L10,5 L0,10 z" fill="#222"/></marker>'
          '<pattern id="hatch" width="6" height="6" patternTransform="rotate(45)" '
          'patternUnits="userSpaceOnUse">'
          '<line x1="0" y1="0" x2="0" y2="6" stroke="#999" stroke-width="1.6"/>'
          '</pattern></defs>\n')

    def node(x, y, w, h, lines, fill="#fff", dash=False, bold=0):
        d = ' stroke-dasharray="5 3"' if dash else ""
        o = (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{fill}" '
             f'stroke="#222" stroke-width="1.3"{d}/>\n')
        for i, ln in enumerate(lines):
            fw = "bold" if i < bold else "normal"
            o += (f'<text x="{x+w/2}" y="{y+21+i*16}" font-size="12" text-anchor="middle" '
                  f'font-weight="{fw}" fill="#222">{esc(ln)}</text>\n')
        return o

    def arrow(x1, y1, x2, y2, dash=False):
        d = ' stroke-dasharray="5 3"' if dash else ""
        return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#222" '
                f'stroke-width="1.2" marker-end="url(#b)"{d}/>\n')

    s += ('<text x="20" y="26" font-size="13.5" font-weight="bold">'
          'Figure 2. The injection and scoring pipelines, and the segment where they '
          'still share a resource.</text>\n')

    # 두 열 헤더
    s += ('<rect x="20" y="44" width="350" height="26" fill="#f2f2f2" stroke="#222" '
          'stroke-width="1.1"/>\n')
    s += ('<text x="195" y="62" font-size="12.5" text-anchor="middle" font-weight="bold">'
          'INJECTION — what a deployed archive actually has</text>\n')
    s += ('<rect x="410" y="44" width="350" height="26" fill="#f2f2f2" stroke="#222" '
          'stroke-width="1.1"/>\n')
    s += ('<text x="585" y="62" font-size="12.5" text-anchor="middle" font-weight="bold">'
          'SCORING — the independent gold</text>\n')

    s += node(20, 88, 350, 44, ["Source text (Hanja)"], bold=1)
    s += node(410, 88, 350, 44, ["Source text (Hanja)"], bold=1)

    s += arrow(195, 132, 195, 152)
    s += arrow(585, 132, 585, 152)

    s += node(20, 156, 350, 52, ["SillokBERT-NER", "automatic extraction — 764 mentions"], bold=1)
    s += node(410, 156, 350, 52, ["NIKH expert annotation (idx_person)",
                                  "human tagging — 527 scored mentions"], bold=1)

    s += arrow(195, 208, 195, 228)
    s += arrow(585, 208, 585, 228)

    # 공유 자원 — 가운데 걸침
    s += ('<rect x="150" y="232" width="480" height="46" rx="3" fill="url(#hatch)" '
          'stroke="#222" stroke-width="1.5"/>\n')
    s += ('<rect x="150" y="232" width="480" height="46" rx="3" fill="#fff" '
          'fill-opacity="0.72" stroke="none"/>\n')
    s += ('<text x="390" y="252" font-size="12.5" text-anchor="middle" font-weight="bold">'
          'SHARED: person-name KB + hanja library</text>\n')
    s += ('<text x="390" y="269" font-size="11.5" text-anchor="middle" fill="#444">'
          '33,002 mapping entries — attaches the Korean reading on both sides</text>\n')

    s += arrow(195, 278, 195, 300)
    s += arrow(585, 278, 585, 300)

    s += node(20, 304, 350, 46, ["385 injected mentions", "placed verbatim in the prompt"], bold=1)
    s += node(410, 304, 350, 46, ["527 scored mentions", "515 after single-character removal"], bold=1)

    # 하단 분해 — 겹침은 양쪽에서, 독립은 채점에서만
    s += arrow(195, 350, 195, 380)
    s += arrow(560, 350, 330, 380)
    s += arrow(600, 350, 600, 380)

    s += node(20, 384, 350, 66,
              ["OVERLAP — 363 (68.9%)",
               "injected and scored: the loop persists",
               "reading matches human translation 97.8%"], fill="#f6f6f6", bold=1)
    s += node(410, 384, 350, 66,
              ["INDEPENDENT — 164 (31.1%)",
               "scored but never injected: capability only",
               "only 4.3% KB-registered"], dash=True, bold=1)

    s += ('<text x="20" y="472" font-size="11.5" fill="#555" font-style="italic">'
          'The pipelines are separate in their entity sets but not in the resource that '
          'supplies the reading —</text>\n')
    s += ('<text x="20" y="489" font-size="11.5" fill="#555" font-style="italic">'
          'which is why the loop survives on 68.9% of the gold.</text>\n')
    return s + "</svg>\n"


# ══════════════════════════════════════════════════════════════════
# F3 — 기저 성능 대 순환 기여
# ══════════════════════════════════════════════════════════════════
def fig3():
    W, H = 700, 520
    L, R_, T, B = 92, 660, 76, 380          # 플롯 영역
    xlo, xhi = 0.0, 0.80
    ylo, yhi = 0.20, 0.80

    def px(v):
        return L + (v - xlo) / (xhi - xlo) * (R_ - L)

    def py(v):
        return B - (v - ylo) / (yhi - ylo) * (B - T)

    xs = [m[1] for m in MODELS]
    ys = [m[2] for m in MODELS]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    sxx = sum((a - mx) ** 2 for a in xs)
    syy = sum((b - my) ** 2 for b in ys)
    slope = sxy / sxx
    icept = my - slope * mx
    r = sxy / (sxx * syy) ** 0.5

    s = HEAD.format(w=W, h=H, f=FONT)
    s += ('<text x="20" y="26" font-size="13.5" font-weight="bold">'
          'Figure 3. The weaker the model, the larger the loop’s contribution.</text>\n')
    s += ('<text x="20" y="46" font-size="12" fill="#444">'
          'Four models, common 240-document set. Loop contribution is the '
          'difference-in-differences of §5.2.</text>\n')

    # 격자
    for gv in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        y = py(gv)
        s += (f'<line x1="{L}" y1="{y:.1f}" x2="{R_}" y2="{y:.1f}" stroke="#e4e4e4" '
              f'stroke-width="1"/>\n')
        s += (f'<text x="{L-10}" y="{y+4:.1f}" font-size="11.5" text-anchor="end" '
              f'fill="#444">{gv:.1f}</text>\n')
    for gv in [0.0, 0.2, 0.4, 0.6, 0.8]:
        x = px(gv)
        s += (f'<line x1="{x:.1f}" y1="{T}" x2="{x:.1f}" y2="{B}" stroke="#e4e4e4" '
              f'stroke-width="1"/>\n')
        s += (f'<text x="{x:.1f}" y="{B+20}" font-size="11.5" text-anchor="middle" '
              f'fill="#444">{gv:.1f}</text>\n')

    s += (f'<line x1="{L}" y1="{T}" x2="{L}" y2="{B}" stroke="#222" stroke-width="1.3"/>\n')
    s += (f'<line x1="{L}" y1="{B}" x2="{R_}" y2="{B}" stroke="#222" stroke-width="1.3"/>\n')

    # 회귀선 — 플롯 영역 안으로 클리핑한다
    pts = []
    for xv in (xlo, xhi):
        yv = slope * xv + icept
        if ylo <= yv <= yhi:
            pts.append((xv, yv))
    for yv in (ylo, yhi):
        xv = (yv - icept) / slope
        if xlo <= xv <= xhi:
            pts.append((xv, yv))
    pts = sorted(set(round(p[0], 6) and p for p in pts))[:2]
    (ax, ay), (bx_, by_) = pts[0], pts[-1]
    s += (f'<line x1="{px(ax):.1f}" y1="{py(ay):.1f}" '
          f'x2="{px(bx_):.1f}" y2="{py(by_):.1f}" stroke="#888" '
          f'stroke-width="1.4" stroke-dasharray="7 4"/>\n')

    # 점 — 형태로 구분(흑백 안전)
    SHAPES = ["circle", "square", "triangle", "diamond"]
    for (name, bx, by, _), sh in zip(MODELS, SHAPES):
        cx, cy = px(bx), py(by)
        if sh == "circle":
            s += f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6.5" fill="#222"/>\n'
        elif sh == "square":
            s += (f'<rect x="{cx-6:.1f}" y="{cy-6:.1f}" width="12" height="12" '
                  f'fill="#fff" stroke="#222" stroke-width="2"/>\n')
        elif sh == "triangle":
            s += (f'<polygon points="{cx:.1f},{cy-7.5:.1f} {cx+7:.1f},{cy+5.5:.1f} '
                  f'{cx-7:.1f},{cy+5.5:.1f}" fill="#666"/>\n')
        else:
            s += (f'<polygon points="{cx:.1f},{cy-8:.1f} {cx+7:.1f},{cy:.1f} '
                  f'{cx:.1f},{cy+8:.1f} {cx-7:.1f},{cy:.1f}" fill="#fff" '
                  f'stroke="#222" stroke-width="2"/>\n')
        # 라벨은 마커·회귀선과 겹치지 않도록 점마다 방향을 달리 둔다
        anchor, ox, oy = "start", 13, -6
        if name == "gemma-3n-E2B":
            anchor, ox, oy = "end", -13, 4
        elif name == "gemma-4-26b":
            anchor, ox, oy = "end", -13, -6
        s += (f'<text x="{cx+ox:.1f}" y="{cy+oy:.1f}" font-size="12" '
              f'text-anchor="{anchor}" font-weight="bold" fill="#222">{esc(name)}</text>\n')
        s += (f'<text x="{cx+ox:.1f}" y="{cy+oy+15:.1f}" font-size="11" '
              f'text-anchor="{anchor}" fill="#555">({bx:.3f}, +{by:.3f})</text>\n')

    s += (f'<text x="{(L+R_)/2:.0f}" y="{B+44}" font-size="12.5" text-anchor="middle">'
          f'baseline entity accuracy (ETS), no injection</text>\n')
    s += (f'<text x="26" y="{(T+B)/2:.0f}" font-size="12.5" text-anchor="middle" '
          f'transform="rotate(-90 26 {(T+B)/2:.0f})">loop contribution '
          f'(difference-in-differences)</text>\n')

    s += (f'<text x="{R_-8}" y="{T+22}" font-size="12" text-anchor="end" fill="#333">'
          f'r = {r:.3f} · slope = {slope:.2f}</text>\n')
    s += (f'<text x="{R_-8}" y="{T+39}" font-size="11" text-anchor="end" '
          f'fill="#777" font-style="italic">n = 4; direction and magnitude only</text>\n')

    NOTES = [
        ("Monotonicity does not depend on the extreme point: dropping Qwen3-4B", "#333", 0),
        ("leaves +0.681, +0.415, +0.294 — still monotone.", "#333", 0),
        ("A capable model already produces the name without help, so it has less", "#555", 1),
        ("to gain from repeating an injected string. The distortion measured here", "#555", 1),
        ("is a lower bound — archives running weaker models are more exposed.", "#555", 1),
    ]
    for i, (ln, col, ital) in enumerate(NOTES):
        st = ' font-style="italic"' if ital else ""
        s += (f'<text x="20" y="{440+i*17}" font-size="11.5" fill="{col}"{st}>'
              f'{esc(ln)}</text>\n')
    return s + "</svg>\n", r, slope


f1 = fig1()
f2 = fig2()
f3, r, slope = fig3()
for name, body in [("F1_polyphony_loop.svg", f1),
                   ("F2_pipeline_flow.svg", f2),
                   ("F3_capability_regression.svg", f3)]:
    (OUT / name).write_text(body, encoding="utf-8")
    print(f"  {name}  ({len(body):,} bytes)")

print(f"\nF3 회귀: r = {r:.4f} · 기울기 = {slope:.4f}")
print(f"저장 위치: {OUT}")
