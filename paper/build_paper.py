"""Build the manuscript in the IAES (IJ-AI) Word format.

    .venv/Scripts/python.exe paper/build_paper.py

Takes the submitted .docx as the template (page setup, headers and footers, title block, abstract
table, declarations, biographies) and replaces title, abstract, keywords, sections 1-5, the
references and the figures with paper/content.py. Output: paper/34781-73836-1-SM.docx.
"""
from __future__ import annotations

import os, re, sys, zipfile
from xml.sax.saxutils import escape

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import content as C

TEMPLATE = os.path.join(HERE, "template", "34781-73836-1-SM.docx")
OUT = os.path.join(HERE, "34781-73836-1-SM.docx")
FIGDIR = os.path.join(HERE, "figures")
TEXT_W = 8788                      # text width, twentieths of a point
EMU_PER_DXA = 635

# ---------------------------------------------------------------- citations
order: list[str] = []


def cite_num(key):
    if key not in C.REFS:
        raise KeyError(f"citation {key} has no reference")
    if key not in order:
        order.append(key)
    return order.index(key) + 1


def render_cites(text):
    """[[c:a,b]] -> [1], [2]; three or more consecutive numbers become a range."""
    text = re.sub(r"\[\[c:([^\]]+)\]\]", lambda m: ", ".join(f"[{cite_num(k.strip())}]" for k in m.group(1).split(",")), text)

    def collapse(m):
        nums = [int(x) for x in re.findall(r"\d+", m.group(0))]
        out, i = [], 0
        while i < len(nums):
            j = i
            while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
                j += 1
            out.append(f"[{nums[i]}]–[{nums[j]}]" if j - i >= 2 else ", ".join(f"[{n}]" for n in nums[i:j + 1]))
            i = j + 1
        return ", ".join(out)

    return re.sub(r"\[\d+\](?:, \[\d+\])+", collapse, text)


# ---------------------------------------------------------------- runs
def rpr(b=False, i=False, sub=False, sup=False, size=None, font=None):
    x = ""
    if font:
        x += f'<w:rFonts w:ascii="{font}" w:hAnsi="{font}" w:cs="{font}"/>'
    if b:
        x += "<w:b/><w:bCs/>"
    if i:
        x += "<w:i/><w:iCs/>"
    if size:
        x += f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>'
    if sub or sup:
        x += f'<w:vertAlign w:val="{"subscript" if sub else "superscript"}"/>'
    return f"<w:rPr>{x}</w:rPr>" if x else ""


def run(text, **kw):
    out = ""
    for part in re.split(r"(⊙)", text):       # not in Times New Roman
        if part:
            f = "Cambria Math" if part == "⊙" else kw.get("font")
            out += f'<w:r>{rpr(**{**kw, "font": f})}<w:t xml:space="preserve">{escape(part)}</w:t></w:r>'
    return out


def runs(text, size=None, bold=False):
    """Inline markup -> runs."""
    text = render_cites(text)
    state = {"b": bold, "i": False, "sub": False, "sup": False}
    out = ""
    for tok in re.split(r"(</?(?:i|b|sub|sup)>)", text):
        m = re.fullmatch(r"<(/?)(i|b|sub|sup)>", tok)
        if m:
            state[m.group(2)] = not m.group(1)
        elif tok:
            out += run(tok, size=size, **state)
    return out


# ---------------------------------------------------------------- paragraphs
SP = '<w:spacing w:line="240" w:lineRule="auto"/>'
EMPTY = f"<w:p><w:pPr>{SP}</w:pPr></w:p>"


def p_body(text):
    return f'<w:p><w:pPr>{SP}<w:ind w:firstLine="720"/><w:jc w:val="both"/></w:pPr>{runs(text)}</w:p>'


def p_h1(num, title):
    return (f'<w:p><w:pPr><w:keepNext/><w:tabs><w:tab w:val="left" w:pos="426"/></w:tabs>{SP}<w:jc w:val="both"/></w:pPr>'
            f'<w:r>{rpr(b=True)}<w:t>{num}</w:t></w:r><w:r>{rpr(b=True)}<w:tab/><w:t>{escape(title)}</w:t></w:r></w:p>')


def p_h2(title):
    return f'<w:p><w:pPr><w:keepNext/>{SP}<w:jc w:val="both"/></w:pPr>{runs(title, bold=True)}</w:p>'


def p_eq(text, n):
    return (f'<w:p><w:pPr><w:tabs><w:tab w:val="center" w:pos="{TEXT_W // 2}"/><w:tab w:val="right" w:pos="{TEXT_W}"/></w:tabs>'
            f'<w:spacing w:before="120" w:after="120" w:line="240" w:lineRule="auto"/></w:pPr>'
            f'<w:r><w:tab/></w:r>{runs(text)}<w:r><w:tab/><w:t>({n})</w:t></w:r></w:p>')


def p_caption(text, size=None, keep=False):
    k = "<w:keepNext/>" if keep else ""
    return f'<w:p><w:pPr>{k}{SP}<w:jc w:val="center"/></w:pPr>{runs(text, size=size)}</w:p>'


_pic = [100]


def p_figure(rid, name, px_w, px_h, width_dxa):
    cx = width_dxa * EMU_PER_DXA
    cy = int(round(cx * px_h / px_w))
    _pic[0] += 1
    return (f'<w:p><w:pPr><w:keepNext/>{SP}<w:jc w:val="center"/></w:pPr><w:r><w:drawing>'
            f'<wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
            f'<wp:effectExtent l="0" t="0" r="0" b="0"/><wp:docPr id="{_pic[0]}" name="{name}"/>'
            f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic>'
            f'<pic:nvPicPr><pic:cNvPr id="{_pic[0]}" name="{name}"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic>'
            f'</wp:inline></w:drawing></w:r></w:p>')


def table(widths, rows, opts):
    assert sum(widths) == TEXT_W, sum(widths)
    size = opts.get("size", 18)
    align = opts.get("align") or (["left"] + ["center"] * (len(widths) - 1))
    line = '<w:{s} w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
    nil = '<w:{s} w:val="nil"/>'
    x = ('<w:tbl><w:tblPr><w:tblStyle w:val="Table2"/>'
         f'<w:tblW w:w="{TEXT_W}" w:type="dxa"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/>'
         '<w:tblLook w:val="0400"/></w:tblPr><w:tblGrid>' + "".join(f'<w:gridCol w:w="{w}"/>' for w in widths) + "</w:tblGrid>")
    for r, row in enumerate(rows):
        assert len(row) == len(widths), row
        head, last = r == 0, r == len(rows) - 1
        x += "<w:tr><w:trPr><w:cantSplit/>" + ("<w:tblHeader/>" if head else "") + "</w:trPr>"
        for c, cell in enumerate(row):
            b = (line if head else nil).format(s="top") + nil.format(s="left") + \
                (line if head or last else nil).format(s="bottom") + nil.format(s="right")
            bold = head or (last and opts.get("bold_last"))
            x += (f'<w:tc><w:tcPr><w:tcW w:w="{widths[c]}" w:type="dxa"/><w:tcBorders>{b}</w:tcBorders>'
                  f'<w:tcMar><w:left w:w="40" w:type="dxa"/><w:right w:w="40" w:type="dxa"/></w:tcMar>'
                  f'<w:vAlign w:val="center"/></w:tcPr><w:p><w:pPr><w:spacing w:before="20" w:after="20" w:line="240" '
                  f'w:lineRule="auto"/><w:jc w:val="{align[c]}"/></w:pPr>{runs(cell, size=size, bold=bold)}</w:p></w:tc>')
        x += "</w:tr>"
    return x + "</w:tbl>"


def p_ref(n, text):
    return (f'<w:p><w:pPr><w:widowControl w:val="0"/><w:ind w:left="426" w:hanging="426"/><w:jc w:val="both"/></w:pPr>'
            f'<w:r>{rpr(size=16)}<w:t>[{n}]</w:t></w:r><w:r>{rpr(size=16)}<w:tab/></w:r>{runs(text, size=16)}</w:p>')


# ---------------------------------------------------------------- template surgery
def split_children(body):
    """Top-level <w:p> / <w:tbl> elements of the body, in order."""
    kids, depth, start = [], 0, None
    for m in re.finditer(r"<(/?)w:(p|tbl)(?=[ >/])[^>]*?(/?)>", body):
        close, selfc = m.group(1), m.group(3)
        if selfc:
            if depth == 0:
                kids.append(body[m.start():m.end()])
            continue
        if not close:
            if depth == 0:
                start = m.start()
            depth += 1
        else:
            depth -= 1
            if depth == 0:
                kids.append(body[start:m.end()])
    return kids


def plain(xml):
    return "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", xml))


def set_par_text(xml, old_start, new_text, exact=False):
    """In xml, give the paragraph whose text starts with (or equals) old_start the text new_text,
    keeping the formatting of its first run."""
    hits = []
    for m in re.finditer(r"<w:p[ >](?:(?!<w:p[ >]).)*?</w:p>", xml, re.S):
        t = plain(m.group(0)).replace("&amp;", "&").strip()
        if (t == old_start) if exact else t.startswith(old_start):
            hits.append(m)
    assert len(hits) == 1, (old_start, len(hits))
    par = hits[0].group(0)
    first = re.search(r"<w:r[ >].*?</w:r>", par, re.S)
    props = re.search(r"<w:rPr>.*?</w:rPr>|<w:rPr/>", first.group(0), re.S)
    new_run = f'<w:r>{props.group(0) if props else ""}<w:t xml:space="preserve">{escape(new_text)}</w:t></w:r>'
    head = par[:first.start()]
    return xml[:hits[0].start()] + head + new_run + "</w:p>" + xml[hits[0].end():]


def main():
    z = zipfile.ZipFile(TEMPLATE)
    files = {n: z.read(n) for n in z.namelist() if not n.endswith("/")}
    doc = files["word/document.xml"].decode("utf-8")
    b0 = doc.index("<w:body>") + len("<w:body>")
    s0 = doc.rindex("<w:sectPr")
    kids = split_children(doc[b0:s0])
    texts = [plain(k).strip() for k in kids]
    i_intro = next(i for i, t in enumerate(texts) if t.endswith("INTRODUCTION"))
    i_fund = texts.index("FUNDING INFORMATION")
    i_refs = texts.index("REFERENCES")
    i_bio = texts.index("BIOGRAPHIES OF AUTHORS")
    i_data = texts.index("DATA AVAILABILITY")

    # front matter: title, abstract, keywords
    front = kids[:i_intro]
    front[0] = set_par_text(front[0], "Terrain-weighted graph aggregation", C.TITLE)
    i_tab = next(i for i, k in enumerate(front) if k.startswith("<w:tbl"))
    t = set_par_text(front[i_tab], "Precision agriculture requires", C.ABSTRACT)
    for old, new in zip(C.OLD_KEYWORDS, ["\x00" + k for k in C.KEYWORDS]):   # marker: no clash between old and new
        t = set_par_text(t, old, new, exact=True)
    front[i_tab] = t.replace("\x00", "")

    # body
    body, rels, media = [], [], {}
    rid = 50
    first_h1 = True
    for item in C.BODY:
        kind = item[0]
        if kind == "h1":
            if not first_h1:
                body += [EMPTY, EMPTY]
            first_h1 = False
            body.append(p_h1(item[1], item[2]))
        elif kind == "h2":
            if not body[-1].startswith("<w:p><w:pPr><w:keepNext/><w:tabs>"):   # no gap right under a section title
                body.append(EMPTY)
            body.append(p_h2(item[1]))
        elif kind == "p":
            body.append(p_body(item[1]))
        elif kind == "eq":
            body.append(p_eq(item[1], item[2]))
        elif kind == "fig":
            _, fn, w, h, cap = item
            rid += 1
            media[f"word/media/{fn}"] = open(os.path.join(FIGDIR, fn), "rb").read()
            rels.append(f'<Relationship Id="rId{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                        f'relationships/image" Target="media/{fn}"/>')
            body += [EMPTY, p_figure(f"rId{rid}", fn, w, h, TEXT_W - 150), p_caption(cap), EMPTY]
        elif kind == "tab":
            _, cap, widths, rows, opts = item
            body += [EMPTY, p_caption(cap, size=18, keep=True), table(widths, rows, opts), EMPTY]
    # drop a blank line directly before a section or subsection gap (after a figure or table)
    clean = []
    for x in body:
        if x == EMPTY and clean and clean[-1] == EMPTY and not (len(clean) > 1 and clean[-2] == EMPTY):
            nxt_is_h1_gap = False
        clean.append(x)
    body = []
    for x in clean:                                  # at most two consecutive blanks
        if x == EMPTY and len(body) >= 2 and body[-1] == EMPTY and body[-2] == EMPTY:
            continue
        body.append(x)

    # declarations (unchanged except data availability), references, biographies
    tail = kids[i_fund - 2:i_refs + 1]
    k = i_data + 1 - (i_fund - 2)
    tail[k] = set_par_text(tail[k], "The data that support the findings", "\x01")
    tail[k] = re.sub(r"<w:r>(?:(?!<w:r>).)*?\x01</w:t></w:r>", lambda m: runs(C.DATA_AVAILABILITY), tail[k], flags=re.S)
    assert "\x01" not in tail[k]
    # CRediT table: the authors state no funding, so the Fu column (last cell of each author row) stays empty
    def no_fu(m):
        row = m.group(0)
        i = row.rfind("<w:tc>")
        return row[:i] + row[i:].replace("✔", "")
    tail = [re.sub(r"<w:tr[ >].*?</w:tr>", no_fu, x, flags=re.S) if x.startswith("<w:tbl") else x for x in tail]
    refs = [p_ref(n + 1, C.REFS[key]) for n, key in enumerate(order)]
    unused = [k for k in C.REFS if k not in order]
    assert not unused, unused
    end = kids[i_bio - 2:]

    new_doc = doc[:b0] + "".join(front + body + tail + refs + end) + doc[s0:]
    assert "image3.png" not in new_doc and 'r:embed="rId8"' not in new_doc
    # language fixes in text kept from the template (no change of content)
    for old, new in [
        ("regarding the publication of this article </w:t>", "regarding the publication of this article.</w:t>"),
        ("Sviatoslav Baluk Master Degree from Lviv Polytechnic National University. He is currently assistant, "
         "Department of Automated Control Systems.",
         "Sviatoslav Baluk received the master’s degree from Lviv Polytechnic National University. He is currently "
         "an assistant at the Department of Automated Control Systems."),
        ("received the philosophy of doctorate degree in", "received the Doctor of Philosophy degree in"),
    ]:
        assert new_doc.count(old) == 1, old
        new_doc = new_doc.replace(old, new)
    files["word/document.xml"] = new_doc.encode("utf-8")

    r = files["word/_rels/document.xml.rels"].decode("utf-8")
    r = re.sub(r'<Relationship Id="rId8"[^>]*/>', "", r)                      # the old Figure 1
    files["word/_rels/document.xml.rels"] = r.replace("</Relationships>", "".join(rels) + "</Relationships>").encode("utf-8")
    files.pop("word/media/image3.png", None)
    files.update(media)

    f1 = files["word/footer1.xml"].decode("utf-8")
    old = "Paper’s should be the fewest possible that accurately describe … ("
    assert old in f1
    files["word/footer1.xml"] = f1.replace(old, escape(C.RUNNING)).encode("utf-8")

    if os.path.exists(OUT):
        os.remove(OUT)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as o:
        names = ["[Content_Types].xml"] + [n for n in files if n != "[Content_Types].xml"]
        for n in names:
            o.writestr(n, files[n])
    words = sum(len(re.sub(r"<[^>]+>|\[\[c:[^\]]+\]\]", " ", it[1]).split()) for it in C.BODY if it[0] == "p")
    print(f"wrote {OUT}: {len(order)} references, {words} words of body text, "
          f"{sum(1 for it in C.BODY if it[0] == 'fig')} figures, {sum(1 for it in C.BODY if it[0] == 'tab')} tables")


if __name__ == "__main__":
    main()
