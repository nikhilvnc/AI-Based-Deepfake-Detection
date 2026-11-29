"""Build an author-review DOCX from the preserved manuscript and evidence ledger.

Run with the bundled document runtime. This converts existing results; it never
trains a model, changes thresholds, or overwrites the scientific source draft.
"""
import hashlib
import json
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/journal-review-20261125'
SOURCE = ROOT / 'docs/JOURNAL_MANUSCRIPT_DRAFT.md'
LEDGER = ROOT / 'output/research/journal-manuscript-revision-20261104/evidence-ledger.json'
AUTHORS = ['Vadla Nikhil Chandra', 'Thalugula Trishank', 'Prashanth Kummari', 'Aiswarya Panda']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inline(p, text):
    pattern = r'(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\[[^\]]+\]\([^)]+\))'
    for part in re.split(pattern, text):
        if not part:
            continue
        link = re.fullmatch(r'\[([^\]]+)\]\(([^)]+)\)', part)
        if link:
            label, target = link.groups()
            if target.startswith('http'):
                rel = p.part.relate_to(target, 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink', is_external=True)
                h = OxmlElement('w:hyperlink'); h.set(qn('r:id'), rel)
                r = OxmlElement('w:r'); t = OxmlElement('w:t'); t.text = label
                r.append(t); h.append(r); p._p.append(h)
            else:
                # Review copy travels separately; retain a human-readable reference,
                # not a broken relative link or machine-local hyperlink.
                p.add_run(label)
        elif part.startswith('**'):
            p.add_run(part[2:-2]).bold = True
        elif part.startswith('*'):
            p.add_run(part[1:-1]).italic = True
        elif part.startswith('`'):
            p.add_run(part[1:-1])
        else:
            p.add_run(part)


def table(doc, rows, widths):
    t = doc.add_table(rows=0, cols=len(rows[0]))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for col, width in zip(t.columns, widths):
        col.width = Inches(width)
    for i, row in enumerate(rows):
        cells = t.add_row().cells
        for j, (cell, value) in enumerate(zip(cells, row)):
            cell.width = Inches(widths[j])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.05
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            inline(p, value)
            for r in p.runs:
                r.font.size = Pt(9.5)
                r.bold = i == 0
            tcpr = cell._tc.get_or_add_tcPr()
            margins = OxmlElement('w:tcMar')
            for side in ('top', 'left', 'bottom', 'right'):
                node = OxmlElement('w:' + side); node.set(qn('w:w'), '75'); node.set(qn('w:type'), 'dxa'); margins.append(node)
            tcpr.append(margins)
            if i == 0:
                fill = OxmlElement('w:shd'); fill.set(qn('w:fill'), 'E8E8E8'); tcpr.append(fill)
        trpr = t.rows[-1]._tr.get_or_add_trPr()
        trpr.append(OxmlElement('w:cantSplit'))
        if i == 0:
            trpr.append(OxmlElement('w:tblHeader'))
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / 'Deepfake_detection_author_review.docx'
    ledger = json.loads(LEDGER.read_text(encoding='utf-8'))
    checked = {}
    for name, digest in ledger['source_sha256'].items():
        path = ROOT / name.replace('\\', '/')
        actual = sha(path)
        if actual != digest:
            raise ValueError(f'Evidence changed: {name}')
        checked[name] = actual
    original = SOURCE.read_bytes().decode('utf-8')
    if sha(SOURCE) != ledger['draft_sha256']:
        raise ValueError('Manuscript differs from its preserved evidence ledger')
    for name, expected in ledger['unchanged_table_block_sha256'].items():
        block = re.search(rf'<!-- BEGIN VERIFIED {name} -->.*?<!-- END VERIFIED {name} -->', original, re.S).group()
        # Match the source revision script, including both marker comments.
        if sha_text(block) != expected:
            raise ValueError(f'Verified table block changed: {name}')

    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.5); sec.page_height = Inches(11)
    sec.top_margin = sec.bottom_margin = Inches(.75)
    sec.left_margin = sec.right_margin = Inches(.75)
    for name in ('Normal', 'Title', 'Subtitle', 'Heading 1', 'Heading 2', 'Heading 3', 'Caption'):
        s = doc.styles[name]; s.font.name = 'Times New Roman'; s.font.color.rgb = RGBColor(0, 0, 0)
        for fonts in s.element.xpath('.//w:rFonts'):
            for attr in list(fonts.attrib):
                if 'theme' in attr.lower(): del fonts.attrib[attr]
        for border in s.element.xpath('.//w:pBdr'):
            border.getparent().remove(border)
    normal = doc.styles['Normal']; normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 1.12
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.widow_control = True
    doc.styles['Title'].font.size = Pt(17)
    for name, size in [('Heading 1', 13), ('Heading 2', 11.5), ('Heading 3', 11)]:
        s = doc.styles[name]; s.font.size = Pt(size); s.font.bold = True
        s.paragraph_format.keep_with_next = True
        s.paragraph_format.space_before = Pt(10); s.paragraph_format.space_after = Pt(5)
    doc.styles['Caption'].font.size = Pt(10)
    doc.styles['Caption'].font.italic = False
    # A plain manuscript uses page numbers; review status is stated on page one.
    sec.header.paragraphs[0].text = ''
    footer = sec.footer.paragraphs[0]; footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run('Page ')
    field = OxmlElement('w:fldSimple'); field.set(qn('w:instr'), 'PAGE'); footer._p.append(field)
    doc.core_properties.title = original.splitlines()[0].lstrip('# ')
    doc.core_properties.author = '; '.join(AUTHORS)
    doc.core_properties.subject = 'Author review copy of completed RQ1 and RQ2 study'
    doc.add_paragraph(doc.core_properties.title, 'Title')
    doc.add_paragraph('Journal neutral author review copy • 25 November 2026', 'Subtitle')
    doc.add_paragraph('; '.join(AUTHORS))
    doc.add_paragraph('Affiliations and corresponding-author details: pending author completion.')
    doc.add_paragraph('This copy reports the completed frozen study. Strong source ranking did not transfer to the evaluated external domain. Scientific interpretation, authorship and declarations require author review before submission.')

    adaptation = (ROOT / 'docs/JOURNAL_TARGET_ADAPTATION.md').read_text(encoding='utf-8')
    abstract = adaptation.split('## Candidate structured abstract')[1].split('## Cover-letter')[0].strip()
    body = original.split('## 1. Introduction', 1)[1]
    source = '## Abstract\n\n' + abstract + '\n\n## 1. Introduction' + body
    # Local artifact appendix belongs in the companion evidence inventory.
    source = source.split('## Appendix B. Local evidence package')[0]
    lines = source.splitlines(); idx = 0; table_no = 0; images = []
    while idx < len(lines):
        line = lines[idx].strip(); idx += 1
        if not line or line.startswith('<!--'):
            continue
        if line.startswith('|'):
            block = [line]
            while idx < len(lines) and lines[idx].strip().startswith('|'):
                block.append(lines[idx].strip()); idx += 1
            rows = [[v.strip() for v in row.strip('|').split('|')] for row in block if not re.match(r'^\|\s*:?-', row)]
            table_no += 1
            if table_no == 2:
                # Keep all verified values, but split wide table into readable panels.
                for label, columns, widths in [('Ranking and coverage', [0,1,2,6,7], [1.15,1.25,2.4,1.1,1.1]),
                                               ('Frozen threshold decisions', [0,1,3,4,5], [1.3,1.4,1.5,1.4,1.4])]:
                    p=doc.add_paragraph('Table 2 — ' + label, 'Caption'); p.paragraph_format.keep_with_next=True
                    table(doc, [[row[c] for c in columns] for row in rows], widths)
            else:
                widths = {1:[2.6,1.1,1.1,1.1,1.1],3:[1.05,1.0,.95,1.15,2.05,.8],4:[1.3,.6,2.55,2.55],5:[2.8,1.4,2.8]}[table_no]
                table(doc, rows, widths)
            continue
        picture = re.match(r'!\[([^\]]+)\]\(([^)]+)\)', line)
        if picture:
            path = (SOURCE.parent / picture.group(2)).resolve()
            p=doc.add_paragraph(); p.paragraph_format.keep_with_next=True
            p.add_run().add_picture(str(path), width=Inches(7))
            doc.inline_shapes[-1]._inline.docPr.set('descr', picture.group(1))
            images.append({'name':path.name,'sha256':sha(path)})
            continue
        heading = re.match(r'^(#{2,4})\s+(.+)', line)
        if heading:
            doc.add_paragraph(heading.group(2), 'Heading ' + str(len(heading.group(1))-1)); continue
        p=doc.add_paragraph(style='Caption' if re.match(r'\*\*(Table|Figure) ', line) else 'Normal')
        if line.startswith('**Table '): p.paragraph_format.keep_with_next=True
        inline(p, line)

    doc.add_page_break()
    doc.add_paragraph('Author completion and submission review', 'Heading 1')
    doc.add_paragraph('The following items remain open. This copy has not been submitted or publicly released.')
    for title, content in [
        ('Journal and publication route', 'The manuscript is journal-neutral as requested. Select a journal and publication route before any journal-specific adaptation or submission.'),
        ('Authors and affiliations', 'The author names and order follow the supplied list: Vadla Nikhil Chandra, Thalugula Trishank, Prashanth Kummari and Aiswarya Panda. Institutional affiliations, the corresponding-author designation and email, and any ORCID identifiers remain to be supplied. All authors must review the manuscript and approve submission.'),
        ('Funding and competing interests', 'Supply actual funding sources and any financial or nonfinancial conflicts. No absence of funding or conflicts is assumed.'),
        ('Contributions and institutional requirements', 'Provide actual author contributions and the applicable institutional ethics/consent determination for reuse of the datasets. Do not infer an exemption from public availability.'),
        ('Data and code availability', 'The supporting artifacts are local. A permitted release and a truthful availability statement remain to be prepared; no public repository is claimed.'),
        ('Closest related paper', 'Full-text comparison with DOI 10.1109/ITT69610.2025.11352938 remains unresolved. The indexed abstract is insufficient to establish which analytical details it omits.'),
        ('Reference and journal formatting', 'Finalize publication metadata, DOI links and figure formats for the selected journal. The current bibliography retains the verified working-draft references.'),
        ('AI assistance', 'An AI coding assistant (Codex) assisted with evaluation and verification code, artifact inspection, reference checks and drafting. Predictions came from executed study code. Authors must review this disclosure against actual use and take responsibility for the final manuscript.'),
    ]:
        p=doc.add_paragraph(); p.add_run(title + '. ').bold=True; p.add_run(content)
    doc.add_paragraph('Evidence preservation', 'Heading 2')
    doc.add_paragraph('This review copy preserves the scientific body and verified result values. It replaces the abstract with the existing structured version, splits Table 2 into two readable panels, embeds the original figures, and adds this author-completion page. The original Markdown, checkpoints and frozen evaluation are preserved.')
    doc.save(dest)
    # Every original table cell must remain in the OOXML tables after reformatting.
    extracted = [[c.text for c in row.cells] for t in doc.tables for row in t.rows]
    table_text='\n'.join(' | '.join(row) for row in extracted)
    for line in original.splitlines():
        if line.startswith('|') and not re.match(r'^\|\s*:?-', line):
            for value in line.strip('|').split('|'):
                if value.strip() not in table_text:
                    raise ValueError(f'Table content lost: {value}')
    result = {'date':'2026-11-25','role':'Journal-neutral author-review DOCX; not submitted', 'authors':AUTHORS,
              'source_sha256':sha(SOURCE),'ledger_sha256':sha(LEDGER),'evidence_sources_verified':checked,
              'verified_table_blocks':ledger['unchanged_table_block_sha256'], 'figures':images,
              'output_sha256':sha(dest),'all_source_table_cells_preserved':True,
              'tables':len(doc.tables),'inline_figures':len(doc.inline_shapes),
              'render_review':'pending', 'unknowns':['affiliations and corresponding author','declarations','final journal selection','closest-paper full text','permitted public release']}
    (OUT/'review-copy-verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'docx':str(dest),'tables':len(doc.tables),'figures':len(images)}))


def sha_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


if __name__ == '__main__':
    main()
