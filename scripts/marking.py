"""Word-level marked rewrite of a python-docx paragraph (same rule as build_revision.py):
the paragraph text is replaced by `new`, the character formatting of the original runs is
kept, and only the tokens that differ are highlighted."""
import re, copy, difflib
import docx

TOK = re.compile(r"\d[\d,.]*\d%?|\d%?|\w+|\s+|[^\w\s]")


def rewrite(p, new, color):
    runs = list(p.runs)
    old = "".join(r.text for r in runs)
    assert old == p.text, "paragraph has text outside plain runs"
    if old == new:
        return False
    owner = [i for i, r in enumerate(runs) for _ in r.text]
    ot, nt = TOK.findall(old), TOK.findall(new)
    assert "".join(ot) == old and "".join(nt) == new
    ostart = [0]
    for t in ot:
        ostart.append(ostart[-1] + len(t))
    segs = []
    ops = difflib.SequenceMatcher(None, ot, nt, autojunk=False).get_opcodes()
    for k, (tag, i1, i2, j1, j2) in enumerate(ops):
        if tag == "equal":
            ws = all(t.isspace() for t in ot[i1:i2])
            hc = color if (0 < k < len(ops) - 1 and ws) else None
            for c in range(ostart[i1], ostart[i2]):
                segs.append((old[c], owner[c], hc))
        elif tag in ("replace", "insert"):
            ref = owner[min(ostart[i1], len(old) - 1)] if old else 0
            if tag == "insert" and i1 > 0 and ostart[i1] > 0:
                ref = owner[ostart[i1] - 1]
            for j in range(j1, j2):
                for ch in nt[j]:
                    segs.append((ch, ref, color))
    out = []
    for ch, ri, hl in segs:
        if out and out[-1][1] == ri and out[-1][2] == hl:
            out[-1][0] += ch
        else:
            out.append([ch, ri, hl])
    first = runs[0]._r
    for text, ri, hl in out:
        el = copy.deepcopy(runs[ri]._r)
        first.addprevious(el)
        r = docx.text.run.Run(el, p)
        r.text = text
        r.font.highlight_color = hl
    for r in runs:
        r._r.getparent().remove(r._r)
    return True


def clear_highlights(doc):
    """Remove every highlight already present (the submitted files carry marks from before
    submission), so that the marked copy shows only the changes of the present revision."""
    n = 0
    for hl in list(doc.element.body.iter(docx.oxml.ns.qn("w:highlight"))):
        hl.getparent().remove(hl); n += 1
    return n


def rename_pass(doc, color):
    """Reviewer 2, comment 11: "declared" -> "entered" in every body paragraph and table cell not
    yet rewritten; returns the number of paragraphs changed."""
    from revision_edits import rename_term
    pars = list(doc.paragraphs)
    seen = set()
    for t in doc.tables:
        for row in t.rows:
            for cl in row.cells:
                if cl._tc in seen:
                    continue
                seen.add(cl._tc)
                pars += cl.paragraphs
    k = 0
    for p in pars:
        new = rename_term(p.text)
        if new != p.text:
            rewrite(p, new, color); k += 1
    return k


_LR = [(r"\bthe 14,998 declared products\b", "the 14,998 products with an entered value"),
       (r"\bevery declared product\b", "every product with an entered value"),
       (r"\b([Aa]) declared (value|FVL)", lambda m: ("An" if m.group(1) == "A" else "an") + " entered " + m.group(2)),
       (r"\bdeclared(?=[ -](?:value|values|FVL|sample)\b)", "entered"),
       (r"\bDeclared(?= value\b)", "Entered")]


def letter_rename(doc, skip_from=None, skip_to=None):
    """Author prose of a response letter in the revised terminology ("entered"). Bold text (the reviewers'
    comments), highlighted quotations of the manuscript, the terminology note, and the paragraphs between the
    headings skip_from and skip_to (the comment that discusses the term) are left as written; "declared" in the
    sense of a disclosure (an AI tool declared) and "declared nutrients" are not matched."""
    import re as _r
    n, skipping = 0, False
    pars = [(q, False) for q in doc.paragraphs] + [(q, True) for t in doc.tables for row in t.rows
                                                   for c in row.cells for q in c.paragraphs]
    seen = set()
    for p, in_table in pars:      # bold in a table is a header row of the authors' own table
        if id(p._p) in seen:
            continue
        seen.add(id(p._p))
        t = p.text.strip()
        if skip_from and t == skip_from:
            skipping = True
        elif skip_to and t == skip_to:
            skipping = False
        if skipping or t.startswith("Terminology.") or "eclared" not in t:
            continue
        for r in p.runs:
            if (r.bold and not in_table) or r.font.highlight_color or "eclared" not in r.text:
                continue
            new = r.text
            for pat, rep in _LR:
                new = _r.sub(pat, rep, new)
            if new != r.text:
                n += 1
                r.text = new
    return n
