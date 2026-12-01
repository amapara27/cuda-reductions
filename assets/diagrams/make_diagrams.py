"""README diagrams -> assets/diagrams/<name>_<light|dark>.svg

  overview                    the README hero: one tree with four combine operations, shared memory then shuffles,
                              and where it leads (FlashAttention's inner loop)
  tree_reduction              one block's sum, step by step, shared memory -> registers
  softmax_two_pass_vs_online  five launches through global memory vs one kernel with (m, s) on chip
  welford_merge               two (n, mean, M2) states merging into one, with a worked example

usage: python assets/diagrams/make_diagrams.py        (standard library only)
Palette (same as ~/Projects/sgemm): neutral greys, one accent (NVIDIA green, as in the README badges) for
registers / the math / the key idea, and red only for the costly path (round trips through global memory).
"""
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).parent
FONT = "DejaVu Sans, Verdana, Segoe UI, Helvetica, Arial, sans-serif"
MONO = "DejaVu Sans Mono, Menlo, Consolas, monospace"

# ---------------------------------------------------------------- numbers, from kernels/*.cuh and scripts/*/runner.cu
SIZE = 32768                      # SIZE in every kernel and runner
BLOCK = 128                       # threads per block: sum_naive, sum_shuffle, max_reduce, softmax_two_pass
WARP = 32
ONLINE_BLOCK = 1024               # softmax_online and layer_norm: one block of 1024 threads
BLOCKS = SIZE // (BLOCK * 2)      # 128 blocks, each thread adds 2 inputs as it loads them
PER_THREAD = SIZE // ONLINE_BLOCK  # 32 elements per thread in the strided loops
WARPS = ONLINE_BLOCK // WARP      # 32 warps to merge in the block-level step
SHUFFLES = WARP.bit_length() - 1  # 5 shuffle steps: offsets 16, 8, 4, 2, 1
TREE = [BLOCK * 2 >> i for i in range((BLOCK * 2).bit_length())]   # 256, 128, ..., 1 values per step
SHARED_ROWS = [n for n in TREE[1:] if n >= WARP]                     # 128, 64, 32 live in shared memory
NAIVE_BARRIERS = 1 + (BLOCK.bit_length() - 1)                        # sum_naive: after the load + 7 tree steps
SHUFFLE_BARRIERS = len(SHARED_ROWS)                                  # sum_shuffle: after the load + 2 steps

# two-pass pipeline (scripts/two-pass/runner.cu): kernel, grid, what it reads, what it writes (name, floats)
TWO_PASS = [("partial_max", BLOCKS, "in", [("partial maxes", BLOCKS)]),
            ("full_max", 1, f"{BLOCKS} partial maxes", [("max", 1)]),
            ("exp_sum", BLOCKS, "in and max", [("exp(x − max)", SIZE), ("partial sums", BLOCKS)]),
            ("full_sum", 1, f"{BLOCKS} partial sums", [("sum", 1)]),
            ("normalize", SIZE // BLOCK, "exp array and sum", [])]
INTERMEDIATES = [w for *_, ws in TWO_PASS for w in ws]
INTERMEDIATE_FLOATS = sum(n for _, n in INTERMEDIATES)

# Welford worked example
WELFORD_A, WELFORD_B = [1, 3], [5, 7, 9]


def welford(xs):
    """the per-element update in layer_norm's first loop"""
    n, mean, m2 = 0, 0.0, 0.0
    for x in xs:
        n += 1
        d = x - mean
        mean += d / n
        m2 += d * (x - mean)
    return n, mean, m2


def chan_merge(a, b):
    """the lane / warp merge in layer_norm"""
    (na, ma, m2a), (nb, mb, m2b) = a, b
    n, d = na + nb, mb - ma
    return n, ma + d * nb / n, m2a + m2b + d * d * na * nb / n


THEMES = {
    "light": dict(card="#fafafa", node="#171717", node_stroke="#171717", title="#fafafa", sub="#a3a3a3",
                  out_fill="#ffffff", out_stroke="#a3a3a3", out_title="#0a0a0a", out_sub="#737373",
                  arrow="#404040", legend="#525252", ink="#0a0a0a", muted="#737373", line="#e5e5e5",
                  strong="#171717", band="#f0f0f0", soft="#a3a3a3", soft_ink="#0a0a0a"),
    "dark": dict(card="#0a0a0a", node="#262626", node_stroke="#262626", title="#fafafa", sub="#a3a3a3",
                 out_fill="#0a0a0a", out_stroke="#525252", out_title="#fafafa", out_sub="#a3a3a3",
                 arrow="#a3a3a3", legend="#a3a3a3", ink="#fafafa", muted="#a3a3a3", line="#262626",
                 strong="#e5e5e5", band="#171717", soft="#404040", soft_ink="#fafafa"),
}
ACCENTS = {   # fill, title, subtitle, label text (light, dark)
    "accent": dict(fill="#76b900", title="#0a0a0a", sub="#1a2e05", label=("#4d7c0f", "#8fd400")),
    "red": dict(fill="#ef4444", title="#ffffff", sub="#fee2e2", label=("#dc2626", "#f87171")),
}
ACCENT = ACCENTS["accent"]["fill"]

W, H = 232, 72            # default node size
R = 12                    # corner radius
PAD = 44                  # card padding


# ---------------------------------------------------------------- primitives (as in sgemm's generator)
def text(x, y, s, size, fill, anchor="start", weight="normal", extra=""):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}"{extra}>{escape(s)}</text>')


def mono(x, y, s, size, fill, anchor="start", weight="normal"):
    return text(x, y, s, size, fill, anchor, weight, f' font-family="{MONO}"')


def label_color(theme, accent):
    return ACCENTS[accent]["label"][0 if theme == "light" else 1]


def style(kind, theme):
    """(fill, stroke, title colour, subtitle colour, dash) for a node kind"""
    t = THEMES[theme]
    if kind == "dark":
        return t["node"], t["node_stroke"], t["title"], t["sub"], ""
    if kind in ("strong", "soft"):                     # cells in the tree diagram
        return t[kind], t[kind], t["card"], t["muted"], ""
    if kind in ("outline", "wip"):
        dash = ' stroke-dasharray="6 5"' if kind == "wip" else ""
        return t["out_fill"], t["out_stroke"], t["out_title"], t["out_sub"], dash
    a = ACCENTS[kind]
    return a["fill"], a["fill"], a["title"], a["sub"], ""


def box(x, y, title, sub, kind, theme, w=W, h=H, size=15, sub_size=12):
    fill, stroke, tc, sc, dash = style(kind, theme)
    cx = x + w / 2
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{R}" fill="{fill}" stroke="{stroke}" '
           f'stroke-width="1.5"{dash}/>']
    if not sub:
        return out + [text(cx, y + h / 2 + size * 0.35, title, size, tc, "middle", "700")]
    return out + [text(cx, y + h / 2 - 5, title, size, tc, "middle", "700"),
                  text(cx, y + h / 2 + 16, sub, sub_size, sc, "middle")]


def arrow(x1, y1, x2, y2, theme, dashed=False, color=None, marker="head"):
    dash = ' stroke-dasharray="5 5"' if dashed else ""
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color or THEMES[theme]["arrow"]}" '
            f'stroke-width="1.75"{dash} marker-end="url(#{marker})"/>')


def side_path(x, y1, y2, out, theme, dashed=False, color=None, marker="head", x_end=None):
    """leave a node's side at y1, run `out` px sideways (negative = left), turn to y2, come back to x_end"""
    r, s, v = 10, 1 if out > 0 else -1, 1 if y2 > y1 else -1
    xe = x if x_end is None else x_end
    d = (f"M{x},{y1} H{x + out - s * r} Q{x + out},{y1} {x + out},{y1 + v * r} "
         f"V{y2 - v * r} Q{x + out},{y2} {x + out - s * r},{y2} H{xe + s * 6}")
    dash = ' stroke-dasharray="5 5"' if dashed else ""
    return (f'<path d="{d}" stroke="{color or THEMES[theme]["arrow"]}" stroke-width="1.75" fill="none"{dash} '
            f'marker-end="url(#{marker})"/>')


def swatch(kind, theme):
    fill, stroke, _, _, dash = style(kind, theme)
    return fill, stroke, dash.replace("6 5", "3 2")


def legend(items, cx, y, theme):
    """one centred row of (kind, label) swatches"""
    widths = [40 + 7.2 * len(lab) for _, lab in items]
    x, out = cx - sum(widths) / 2, []
    for (kind, lab), w in zip(items, widths):
        fill, stroke, dash = swatch(kind, theme)
        out.append(f'<rect x="{x}" y="{y - 11}" width="14" height="14" rx="4" fill="{fill}" stroke="{stroke}" '
                   f'stroke-width="1.5"{dash}/>')
        out.append(text(x + 22, y + 1, lab, 12.5, THEMES[theme]["legend"]))
        x += w
    return out


def card(w, h, theme, body):
    t = THEMES[theme]
    red = label_color(theme, "red")
    marker = ('<marker id="{id}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" '
              'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{fill}"/></marker>')
    return "\n".join([f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
                      f'font-family="{FONT}">',
                      "<defs>" + marker.format(id="head", fill=t["arrow"]) + marker.format(id="red", fill=red)
                      + "</defs>",
                      f'<rect width="{w}" height="{h}" rx="14" fill="{t["card"]}"/>'] + body + ["</svg>"])


def panel_title(cx, title, sub, theme, y=52):
    t = THEMES[theme]
    return [text(cx, y, title, 15, t["ink"], "middle", "bold"), text(cx, y + 20, sub, 12, t["muted"], "middle")]


def bracket(x, y1, y2, lines, color, theme, size=12):
    """a ] bracket from y1 to y2 with stacked labels to its right"""
    out = [f'<path d="M{x - 6},{y1} H{x} V{y2} H{x - 6}" stroke="{color}" stroke-width="1.75" fill="none"/>']
    y0 = (y1 + y2) / 2 - (len(lines) - 1) * 8 + 4
    for i, (s, is_code) in enumerate(lines):
        fn = mono if is_code else text
        out.append(fn(x + 12, y0 + i * 16, s, size, color, weight="bold"))
    return out


# ---------------------------------------------------------------- overview
def overview(theme):
    t = THEMES[theme]
    acc = label_color(theme, "accent")
    W_, H_ = 1560, 600
    sep1, sep2 = 540, 1090
    c1, c2, c3 = sep1 / 2, (sep1 + sep2) / 2, (sep2 + W_) / 2
    body = [f'<line x1="{x}" y1="40" x2="{x}" y2="{H_ - 50}" stroke="{t["line"]}" stroke-width="1"/>'
            for x in (sep1, sep2)]

    # ---- panel 1: the same halving tree, four different states and merges
    body += panel_title(c1, "One tree, four combine operations", "the tree stays the same; only the merge changes",
                        theme)
    levels = [8, 4, 2, 1]
    ys = [112, 146, 180, 212]
    pos = [[c1 + (i - (n - 1) / 2) * (36 * 8 / n) for i in range(n)] for n in levels]
    for li in range(len(levels) - 1):
        for i, x in enumerate(pos[li]):
            body.append(f'<line x1="{x}" y1="{ys[li]}" x2="{pos[li + 1][i // 2]}" y2="{ys[li + 1]}" '
                        f'stroke="{t["out_stroke"]}" stroke-width="1.5"/>')
    for li, n in enumerate(levels):
        for x in pos[li]:
            fill = ACCENT if n == 1 else (t["out_fill"] if li == 0 else t["strong"])
            body.append(f'<circle cx="{x}" cy="{ys[li]}" r="6.5" fill="{fill}" stroke="'
                        f'{ACCENT if n == 1 else t["out_stroke"] if li == 0 else t["strong"]}" stroke-width="1.5"/>')
    body.append(text(c1 + 165, ys[0] + 4, "partial results", 11.5, t["muted"]))
    body.append(text(c1 + 30, ys[-1] + 4, "merged", 11.5, acc, weight="bold"))
    ops = [("Sum · state: 1 float", "a + b", "dark"),
           ("Max · state: 1 float", "max(a, b)", "dark"),
           ("Softmax · state: (m, s)", "m = max(m_a, m_b),  s = s_a·e^(m_a − m) + s_b·e^(m_b − m)", "accent"),
           ("Layer norm · state: (n, mean, M2)", "M2 = M2_a + M2_b + δ²·n_a·n_b / n", "dark")]
    bw = 452
    for i, (ti, sub, kind) in enumerate(ops):
        body += box(c1 - bw / 2, 246 + i * 74, ti, sub, kind, theme, w=bw, h=62, size=14, sub_size=12)

    # ---- panel 2: one block's tree, shared memory steps then register shuffles
    body += panel_title(c2, "Shared memory, then shuffles",
                        f"one block: {BLOCK} threads, {BLOCK * 2} inputs (sum_shuffle)", theme)
    x0, top, pitch, bh = sep1 + 100, 108, 44, 22
    rows = TREE
    ry = {n: top + i * pitch for i, n in enumerate(rows)}
    for n in rows:
        y = ry[n]
        if n == rows[0]:
            attr = f'fill="{t["out_fill"]}" stroke="{t["out_stroke"]}" stroke-width="1.5"'
        elif n in SHARED_ROWS:
            attr = f'fill="{t["strong"]}"'
        else:
            attr = f'fill="{ACCENT}"'
        body.append(f'<rect x="{x0}" y="{y}" width="{max(3, n)}" height="{bh}" rx="3" {attr}/>')
        body.append(text(x0 - 14, y + 16, f"{n}", 13, t["ink"], "end", "bold"))
    body.append(text(x0 + 2 * BLOCK + 14, ry[rows[0]] + 16, "inputs", 12, t["muted"]))
    sh_top, sh_bot = ry[SHARED_ROWS[0]], ry[SHARED_ROWS[-1]] + bh
    for n in SHARED_ROWS:                                   # a barrier after every shared-memory step
        y = ry[n] + bh + 11
        body.append(f'<line x1="{x0}" y1="{y}" x2="{x0 + 2 * BLOCK - 40}" y2="{y}" stroke="{t["muted"]}" '
                    f'stroke-width="1.25" stroke-dasharray="3 3"/>')
    body.append(text(x0 + 2 * BLOCK - 34, ry[SHARED_ROWS[-1]] + bh + 15, "barrier", 10.5, t["muted"]))
    bx = x0 + 2 * BLOCK + 22
    body += bracket(bx, sh_top, sh_bot, [("shared memory", False), ("__syncthreads()", True),
                                         ("after each step", False)], t["ink"], theme)
    reg = [n for n in rows[1:] if n < WARP]
    body += bracket(bx - 150, ry[reg[0]], ry[reg[-1]] + bh,
                    [("registers", False), ("__shfl_down_sync", True), (f"{SHUFFLES} steps,", False),
                     ("no barriers", False)], acc, theme)
    body.append(text(c2, 500, f"sum_naive keeps all {len(TREE) - 1} steps in shared memory: {NAIVE_BARRIERS} barriers",
                     12, t["muted"], "middle"))
    body.append(text(c2, 520, f"sum_shuffle: {SHUFFLE_BARRIERS} barriers, then {SHUFFLES} shuffles", 12,
                     t["ink"], "middle", "bold"))

    # ---- panel 3: where it leads
    body += panel_title(c3, "Where it leads", "the merge becomes FlashAttention's inner loop", theme)
    nw, nh = 380, 72
    steps = [("Tree reductions", "sum and max: shared memory, then shuffles", "dark"),
             ("Online softmax", "running (m, s), rescaled by e^(m − m_new)", "accent"),
             ("FlashAttention inner loop", "(m, ℓ, O_acc) per K/V tile; S is never stored", "wip")]
    yy = [118, 262, 406]
    for (ti, sub, kind), y in zip(steps, yy):
        body += box(c3 - nw / 2, y, ti, sub, kind, theme, w=nw, h=nh)
    for i, lab in enumerate(["merge a running max and sum", "rescale O_acc the same way"]):
        y1, y2 = yy[i] + nh, yy[i + 1] - 6
        body.append(arrow(c3, y1, c3, y2, theme))
        body.append(text(c3 + 12, (y1 + y2) / 2 + 4, lab, 12, acc, weight="bold"))
    body.append(text(c3, 510, "github.com/amapara27/flash-attention", 12, t["muted"], "middle"))
    body.append(text(PAD, H_ - 18, f"Counts come from kernels/*.cuh: SIZE = {SIZE:,}, {BLOCK} threads per block "
                     f"for the tree kernels. Bar widths in the middle panel are proportional to the values left. "
                     f"Nothing here is a timing.", 11, t["muted"]))
    return card(W_, H_, theme, body)


# ---------------------------------------------------------------- tree reduction, step by step
def cells(n):
    """the indices to draw for a row of n values: a few of each half and an ellipsis (None)"""
    h = n // 2
    if n <= 8:
        return list(range(h)) + ["gap"] + list(range(h, n)) if n > 1 else [0]
    return [0, 1, 2, None, h - 1, "gap", h, h + 1, None, n - 1]


def tree_reduction(theme):
    t = THEMES[theme]
    acc = label_color(theme, "accent")
    W_, H_ = 1240, 920
    cw, ch, cg = 38, 30, 5                      # cell width, height, gap
    x0, code_x = 210, 650
    top, pitch, switch = 128, 64, 48            # first row, row pitch, extra room at the switch to registers
    body = panel_title(W_ / 2, "One block's reduction, step by step",
                       f"sum_shuffle: {BLOCK} threads add {BLOCK * 2} inputs. max_reduce and the two-pass softmax "
                       "kernels use the same tree.", theme, y=48)
    ys, y = {}, top
    for n in TREE:
        ys[n] = y
        y += pitch + (switch if n == WARP else 0)

    # region bands: shared memory, then registers
    sh0, sh1 = ys[SHARED_ROWS[0]] - 14, ys[SHARED_ROWS[-1]] + ch + 14
    rg0, rg1 = ys[WARP // 2] - 14, ys[1] + ch + 14
    body.append(f'<rect x="{PAD - 14}" y="{sh0}" width="{W_ - 2 * PAD + 28}" height="{sh1 - sh0}" rx="10" '
                f'fill="{t["band"]}"/>')
    body.append(f'<rect x="{PAD - 14}" y="{rg0}" width="{W_ - 2 * PAD + 28}" height="{rg1 - rg0}" rx="10" '
                f'fill="{ACCENT}" fill-opacity="0.10" stroke="{ACCENT}" stroke-opacity="0.5"/>')
    for (a, b, lab, col) in [(sh0, sh1, "SHARED MEMORY", t["muted"]), (rg0, rg1, "REGISTERS", acc)]:
        my = (a + b) / 2
        body.append(text(PAD + 4, my, lab, 11, col, "middle", "bold",
                         f' letter-spacing="1.5" transform="rotate(-90 {PAD + 4} {my})"'))

    soft_acc = f'fill="{ACCENT}" fill-opacity="0.35"'
    ops = {BLOCK: ("sdata[t] = in[i] + in[i + 128]", "each thread adds 2 inputs as it loads them"),
           **{n: (f"if (t < {n}) sdata[t] += sdata[t + {n}]", "the lower half adds the upper half")
              for n in SHARED_ROWS[1:]},
           **{n: (f"reg += __shfl_down_sync(mask, reg, {n})", f"lane i adds lane i + {n}'s register")
              for n in TREE if n < WARP}}
    ops[1] = (ops[1][0], "lane 0 holds the block's sum → out[blockIdx.x]")
    for n in TREE:
        y = ys[n]
        x = x0
        for c in cells(n):
            if c == "gap":                             # lower half + upper half, slot by slot
                body.append(text(x + 12, y + ch / 2 + 6, "+", 18, t["ink"], "middle", "bold"))
                x += 24 + cg
                continue
            if c is None:
                body.append(text(x + 10, y + ch / 2 + 5, "…", 14, t["muted"], "middle", "bold"))
                x += 20 + cg
                continue
            last = n == 1
            lower = c < n // 2 or last
            if n == TREE[0]:
                attr, ink = f'fill="{t["out_fill"]}" stroke="{t["out_stroke"]}" stroke-width="1.25"', t["ink"]
            elif n >= WARP:
                attr, ink = (f'fill="{t["strong"]}"', t["card"]) if lower else (f'fill="{t["soft"]}"', t["soft_ink"])
            else:
                attr, ink = (f'fill="{ACCENT}"', "#0a0a0a") if lower else (soft_acc, t["ink"])
            body.append(f'<rect x="{x}" y="{y}" width="{cw}" height="{ch}" rx="5" {attr}/>')
            body.append(text(x + cw / 2, y + ch / 2 + 4, str(c), 11, ink, "middle", "bold"))
            x += cw + cg
        where = "inputs in global memory" if n == TREE[0] else (
            "values in shared memory" if n >= WARP else ("lanes in registers" if n > 1 else "lane, the result"))
        body.append(text(x0 - 22, y + 13, f"{n}", 17, t["ink"], "end", "bold"))
        body.append(text(x0 - 22, y + 28, where, 10.5, t["muted"], "end"))
        if n in ops:
            code, note = ops[n]
            body.append(mono(code_x, y + 12, code, 12.5, t["ink"], weight="bold"))
            body.append(text(code_x, y + 29, note, 11.5, t["muted"]))

    # barriers after every shared-memory step
    for n in SHARED_ROWS:
        y = ys[n] + ch + (pitch - ch) / 2 + 1
        body.append(mono(code_x, y + 4, "__syncthreads()", 11.5, label_color(theme, "red"), weight="bold"))
        body.append(text(code_x + 122, y + 4, "the whole block waits", 11, t["muted"]))

    # the switch to registers
    sy = ys[WARP] + ch + 14 + (ys[WARP // 2] - 14 - ys[WARP] - ch - 14) / 2 + 4
    body.append(text(code_x, sy + 2, f"reg = sdata[t]", 12.5, acc, weight="bold", extra=f' font-family="{MONO}"'))
    body.append(text(code_x + 120, sy + 2, f"{WARP} values left: one warp, one value per lane", 12, acc,
                     weight="bold"))

    stats_y = ys[1] + ch + 70
    for cx, big, cap in [(W_ / 2 - 260, f"{SHUFFLE_BARRIERS} + {SHUFFLES}", "barriers + shuffles in sum_shuffle"),
                         (W_ / 2, f"{NAIVE_BARRIERS}", "barriers in sum_naive (no shuffles)"),
                         (W_ / 2 + 260, f"{BLOCKS}", f"blocks for {SIZE:,} inputs, 1 partial each")]:
        body.append(text(cx, stats_y, big, 24, t["ink"], "middle", "bold"))
        body.append(text(cx, stats_y + 22, cap, 11.5, t["muted"], "middle"))
    body += legend([("outline", "Input in global memory"), ("strong", "Kept, in shared memory"),
                    ("soft", "Upper half, added in"), ("accent", "Kept, in a register")], W_ / 2, H_ - 72, theme)
    body.append(text(PAD, H_ - 38, "Each row folds in half: slot i of its lower half + slot i of its upper half gives slot i "
                     "of the row below, for every i at once.", 11, t["muted"]))
    body.append(text(PAD, H_ - 18, "The code beside each row is the step that produced it. Indices are thread ids "
                     "(shared memory) and lane ids (registers). mask = 0xffffffff, all 32 lanes.", 11, t["muted"]))
    return card(W_, H_, theme, body)


# ---------------------------------------------------------------- two-pass vs online softmax
def softmax_two_pass_vs_online(theme):
    t = THEMES[theme]
    acc, red = label_color(theme, "accent"), label_color(theme, "red")
    W_, H_ = 1240, 900
    body = [f'<line x1="{W_ / 2}" y1="40" x2="{W_ / 2}" y2="{H_ - 76}" stroke="{t["line"]}" stroke-width="1"/>']

    def stat(cx, big, cap, cap2=""):
        body.append(text(cx, 770, big, 24, t["ink"], "middle", "bold"))
        body.append(text(cx, 792, cap, 11.5, t["muted"], "middle"))
        if cap2:
            body.append(text(cx, 807, cap2, 11.5, t["muted"], "middle"))

    # ---- left: five launches, every intermediate written to global memory and read back
    c1 = W_ / 4
    body += panel_title(c1, "Two-pass softmax", f"{len(TWO_PASS)} kernel launches, every intermediate through "
                        "global memory", theme)
    kx, kw, kh = 50, 270, 64
    gx, gw = 392, 186
    top, pitch = 128, 112
    body.append(text(kx + kw / 2, top - 16, "kernel launches", 11.5, t["muted"], "middle", "bold"))
    body.append(text(gx + gw / 2, top - 16, "global memory", 11.5, t["muted"], "middle", "bold"))
    chips = {}
    for k, (name, grid, reads, writes) in enumerate(TWO_PASS):
        y = top + k * pitch
        body += box(kx, y, f"{k + 1} · {name}", f"{grid} block{'s' if grid > 1 else ''} · reads {reads}", "dark",
                    theme, w=kw, h=kh, size=14, sub_size=11.5)
        ch = 44 if len(writes) == 1 else 30
        for j, (wname, floats) in enumerate(writes):
            cy = y + (kh - ch) / 2 if len(writes) == 1 else y - 4 + j * (ch + 12)
            body += box(gx, cy, wname, f"{floats:,} float{'s' if floats > 1 else ''}", "outline", theme,
                        w=gw, h=ch, size=12.5, sub_size=11) if len(writes) == 1 else \
                [f'<rect x="{gx}" y="{cy}" width="{gw}" height="{ch}" rx="9" fill="{t["out_fill"]}" '
                 f'stroke="{t["out_stroke"]}" stroke-width="1.5"/>',
                 text(gx + gw / 2, cy + ch / 2 + 4, f"{wname} · {floats:,}", 12, t["out_title"], "middle", "bold")]
            my = cy + ch / 2
            body.append(arrow(kx + kw, my, gx - 6, my, theme, color=red, marker="red"))
            chips[wname] = (cy, ch)
    # read-backs: each intermediate goes back into the next kernel
    def back(wname, k_to, ky_off):
        cy, ch = chips[wname]
        ty = top + k_to * pitch + ky_off
        body.append(f'<path d="M{gx},{cy + ch - 4} L{kx + kw + 6},{ty}" stroke="{red}" stroke-width="1.75" '
                    f'stroke-dasharray="5 5" fill="none" marker-end="url(#red)"/>')
    back("partial maxes", 1, 10)
    back("max", 2, 14)
    back("partial sums", 3, 10)
    back("sum", 4, 14)
    cy, ch = chips["exp(x − max)"]                       # the exp array skips a launch, so it goes round the side
    body.append(side_path(gx + gw, cy + ch / 2, top + 4 * pitch + 46, 22, theme, dashed=True, color=red,
                          marker="red", x_end=kx + kw))
    body.append(text(gx + 12, top + 4 * pitch + 40, "read back", 11.5, red, weight="bold"))
    body.append(text((kx + kw + gx) / 2, top + kh / 2 - 8, "write", 11.5, red, "middle", "bold"))
    body.append(text(kx + kw + 16, top + kh + 34, "read back", 11.5, red, weight="bold"))
    oy = top + 4 * pitch + kh + 34
    body.append(arrow(kx + kw / 2, top + 4 * pitch + kh, kx + kw / 2, oy - 6, theme))
    body += box(kx + kw / 2 - 120, oy, "out", f"{SIZE:,} floats", "outline", theme, w=240, h=44, size=13,
                sub_size=11)
    stat(c1 - 190, f"{len(TWO_PASS)}", "kernel launches")
    stat(c1, f"{len(INTERMEDIATES)}", "global arrays besides out", f"({INTERMEDIATE_FLOATS:,} floats)")
    stat(c1 + 190, "2", "passes over in", "(partial_max, exp_sum)")

    # ---- right: one kernel, (m, s) never leaves the chip
    c2 = 3 * W_ / 4
    body += panel_title(c2, "Online softmax", f"1 launch, 1 block of {ONLINE_BLOCK:,} threads, (m, s) stays on chip",
                        theme)
    nw, nh, rtop, rp = 340, 64, 128, 104
    rows = [("in", f"global memory, {SIZE:,} floats", "outline"),
            ("Loop 1: running (m, s)", f"{PER_THREAD} elements per thread, in registers", "accent"),
            ("Warp merge", f"{SHUFFLES} shuffles of (m, s), registers only", "dark"),
            ("Block merge", f"{WARPS} warp results via shared memory, warp 0", "dark"),
            ("Loop 2: normalize", "out[i] = exp(in[i] − m) / s", "dark"),
            ("out", f"global memory, {SIZE:,} floats", "outline")]
    x2 = c2 - nw / 2
    ry = [rtop + i * rp for i in range(len(rows))]
    for (ti, sub, kind), y in zip(rows, ry):
        body += box(x2, y, ti, sub, kind, theme, w=nw, h=nh, size=14, sub_size=11.5)
    labels = ["first pass over in", None, None, "final (m, s) via shared memory", None]
    for i, lab in enumerate(labels):
        y1, y2 = ry[i] + nh, ry[i + 1] - 6
        body.append(arrow(c2, y1, c2, y2, theme))
        if lab:
            body.append(text(c2 + 12, (y1 + y2) / 2 + 4, lab, 11.5, acc, weight="bold"))
    body.append(side_path(x2 + nw, ry[0] + nh / 2, ry[4] + nh / 2, 34, theme))
    for i, line in enumerate(["second", "pass", "over in"]):
        body.append(text(x2 + nw + 44, ry[2] + nh / 2 - 8 + i * 16, line, 11.5, t["muted"], weight="bold"))
    stat(c2 - 190, "1", "kernel launch")
    stat(c2, "0", "global arrays besides out", "(m, s) lives in registers")
    stat(c2 + 190, "2", "passes over in", "(loop 1, loop 2)")

    body += legend([("outline", "Global memory"), ("dark", "Kernel or on-chip step"), ("accent", "(m, s) in registers"),
                    ("red", "Round trip through global memory")], W_ / 2, H_ - 50, theme)
    body.append(text(PAD, H_ - 18, f"Counted from scripts/two-pass/runner.cu and kernels/softmax_*.cuh, SIZE = "
                     f"{SIZE:,}. A pass over in means every element of the input array is read once.", 11, t["muted"]))
    return card(W_, H_, theme, body)


# ---------------------------------------------------------------- Welford merge
def welford_merge(theme):
    t = THEMES[theme]
    W_, H_ = 1000, 660
    a, b = welford(WELFORD_A), welford(WELFORD_B)
    n, mean, m2 = chan_merge(a, b)
    d = b[1] - a[1]
    g = lambda v: f"{v:g}"
    body = panel_title(W_ / 2, "Merging two Welford states",
                       "how layer_norm combines lanes, then warps: two (n, mean, M2) states become one", theme, y=48)
    bw, bh, by = 360, 72, 112
    xa, xb = 80, W_ - 80 - bw
    lst = lambda xs: "[" + ", ".join(map(str, xs)) + "]"
    body += box(xa, by, f"A = {lst(WELFORD_A)}", f"n_a = {a[0]} · mean_a = {g(a[1])} · M2_a = {g(a[2])}", "dark",
                theme, w=bw, h=bh)
    body += box(xb, by, f"B = {lst(WELFORD_B)}", f"n_b = {b[0]} · mean_b = {g(b[1])} · M2_b = {g(b[2])}", "dark",
                theme, w=bw, h=bh)
    my, mh, mx, mw = 262, 196, 80, W_ - 160
    body.append(arrow(xa + bw / 2, by + bh, xa + bw / 2 + 40, my - 6, theme))
    body.append(arrow(xb + bw / 2, by + bh, xb + bw / 2 - 40, my - 6, theme))
    body.append(f'<rect x="{mx}" y="{my}" width="{mw}" height="{mh}" rx="{R}" fill="{ACCENT}"/>')
    ink, sub = ACCENTS["accent"]["title"], ACCENTS["accent"]["sub"]
    col1, col2 = mx + 36, mx + 470
    body.append(text(col1, my + 32, "merge", 12, sub, weight="bold", extra=' letter-spacing="1"'))
    body.append(text(col2, my + 32, "this example", 12, sub, weight="bold", extra=' letter-spacing="1"'))
    lines = [("n = n_a + n_b", f"{a[0]} + {b[0]} = {n}"),
             ("δ = mean_b − mean_a", f"{g(b[1])} − {g(a[1])} = {g(d)}"),
             ("mean = mean_a + δ · n_b / n", f"{g(a[1])} + {g(d)} · {b[0]}/{n} = {g(mean)}"),
             ("M2 = M2_a + M2_b + δ² · n_a · n_b / n",
              f"{g(a[2])} + {g(b[2])} + {g(d * d)} · {a[0] * b[0]}/{n} = {g(m2)}")]
    for i, (f, v) in enumerate(lines):
        y = my + 68 + i * 34
        body.append(text(col1, y, f, 16, ink, weight="bold"))
        body.append(text(col2, y, v, 16, ink))
    oy, ow = my + mh + 50, 560
    body.append(arrow(W_ / 2, my + mh, W_ / 2, oy - 6, theme))
    direct = welford(WELFORD_A + WELFORD_B)
    body += box(W_ / 2 - ow / 2, oy, f"n = {n} · mean = {g(mean)} · M2 = {g(m2)}",
                f"variance = M2 / n = {g(m2 / n)}, the same as {lst(WELFORD_A + WELFORD_B)} computed directly",
                "outline", theme, w=ow, h=bh)
    assert (n, mean, m2) == direct, (n, mean, m2, direct)
    body.append(text(PAD, H_ - 38, f"M2 is the sum of squared distances from the mean: for A, (1 − 2)² + (3 − 2)² = "
                     f"{g(a[2])}. δ² · n_a · n_b / n is the part of M2 that comes from the gap between the two means.", 11, t["muted"]))
    body.append(text(PAD, H_ - 18, f"layer_norm runs this merge {SHUFFLES} times across a warp's lanes with shuffles, "
                     f"then {SHUFFLES} more times in warp 0 over the {WARPS} warps' states.", 11, t["muted"]))
    return card(W_, H_, theme, body)


def main():
    for name, fn in (("overview", overview), ("tree_reduction", tree_reduction),
                     ("softmax_two_pass_vs_online", softmax_two_pass_vs_online), ("welford_merge", welford_merge)):
        for theme in THEMES:
            (OUT / f"{name}_{theme}.svg").write_text(fn(theme))
    print("wrote", sorted(p.name for p in OUT.glob("*.svg")))


if __name__ == "__main__":
    main()
