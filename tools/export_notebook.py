"""Export the executed notebook with ReportLab and embedded Unicode fonts."""
import base64
from io import BytesIO
from pathlib import Path
import re
import textwrap
import nbformat
import mistune
import matplotlib
from bs4 import BeautifulSoup
from nbconvert import HTMLExporter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Preformatted, Spacer, Image, Table, TableStyle, PageBreak, KeepTogether

ROOT = Path(__file__).resolve().parents[1]
FONT_DIR = Path(matplotlib.get_data_path()) / 'fonts' / 'ttf'
for name, file in [('Body', 'DejaVuSans.ttf'), ('Bold', 'DejaVuSans-Bold.ttf'),
                   ('Italic', 'DejaVuSans-Oblique.ttf'), ('Mono', 'DejaVuSansMono.ttf')]:
    pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / file)))
pdfmetrics.registerFontFamily('Body', normal='Body', bold='Bold', italic='Italic', boldItalic='Bold')
BLUE, INK = colors.HexColor('#195B72'), colors.HexColor('#193441')
WIDTH = A4[0] - 32 * mm
STYLES = {
    'body': ParagraphStyle('body', fontName='Body', fontSize=9.4, leading=14, textColor=INK,
                           spaceAfter=7, allowWidows=0, allowOrphans=0),
    'h1': ParagraphStyle('h1', fontName='Bold', fontSize=24, leading=29, textColor=BLUE,
                         spaceBefore=16, spaceAfter=12, keepWithNext=True),
    'h2': ParagraphStyle('h2', fontName='Bold', fontSize=16, leading=21, textColor=BLUE,
                         spaceBefore=16, spaceAfter=9, keepWithNext=True),
    'h3': ParagraphStyle('h3', fontName='Bold', fontSize=11, leading=16, textColor=BLUE,
                         spaceBefore=10, spaceAfter=7, keepWithNext=True),
    'code': ParagraphStyle('code', fontName='Mono', fontSize=7.8, leading=10.2,
                           textColor=INK, backColor=colors.HexColor('#F3F7F9'),
                           spaceBefore=4, spaceAfter=8, leftIndent=5, rightIndent=5),
    'output': ParagraphStyle('output', fontName='Mono', fontSize=7.8, leading=10.5,
                             textColor=BLUE, spaceAfter=8),
}


def inline(tag):
    text = str(tag)
    text = re.sub(r'<code[^>]*>', '<font name="Mono" size="8">', text).replace('</code>', '</font>')
    text = text.replace('<strong>', '<b>').replace('</strong>', '</b>')
    text = text.replace('<em>', '<i>').replace('</em>', '</i>')
    return re.sub(r'</?(?:p|blockquote|li|td|th|h[1-6])[^>]*>', '', text)


def markdown_flow(source, attachments=None):
    typed_theory = source.startswith('# Part A - typed theory supplement')
    # Markdown sanitizers do not recognise Jupyter's attachment: URI scheme.
    # Give embedded attachments local aliases before parsing; never fetch them.
    for name in (attachments or {}):
        source = source.replace(f'attachment:{name}', f'__notebook_attachment__/{name}')
    soup = BeautifulSoup(mistune.html(source), 'html.parser')
    flow = []
    for element in soup.children:
        if not getattr(element, 'name', None):
            continue
        if element.name.startswith('h') and element.name in ['h1', 'h2', 'h3', 'h4', 'h5', 'h6']:
            flow.append(Paragraph(inline(element), STYLES.get(element.name, STYLES['h3'])))
        elif element.name in ['ul', 'ol']:
            for index, item in enumerate(element.find_all('li', recursive=False), start=1):
                prefix = f'{index}. ' if element.name == 'ol' else '• '
                flow.append(Paragraph(prefix + inline(item), STYLES['body']))
        elif element.name == 'p' and element.find('img') and not element.get_text(strip=True):
            for tag in element.find_all('img'):
                uri = tag['src']
                if uri.startswith('__notebook_attachment__/'):
                    data = (attachments or {})[uri.removeprefix('__notebook_attachment__/')]['image/png']
                    image = Image(BytesIO(base64.b64decode(data)))
                else:
                    image = Image(str(ROOT / uri))
                scale = min(WIDTH / image.imageWidth, 180 * mm / image.imageHeight, 1)
                image.drawWidth, image.drawHeight = image.imageWidth * scale, image.imageHeight * scale
                flow.extend([image, Spacer(1, 8)])
        elif element.name == 'table':
            rows = [[Paragraph(inline(cell), STYLES['body']) for cell in row.find_all(['td', 'th'])]
                    for row in element.find_all('tr')]
            if rows:
                table = Table(rows, colWidths=[WIDTH / len(rows[0])] * len(rows[0]), repeatRows=1)
                table.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#E3EEF2')),
                                            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                                            ('LINEBELOW', (0, 0), (-1, -1), 0.3, colors.HexColor('#CFDDE2'))]))
                flow.extend([table, Spacer(1, 8)])
        elif element.name == 'pre':
            block = code_flow(element.get_text(), 'code')
            if typed_theory:
                if flow and isinstance(flow[-1], Paragraph):
                    flow[-1].keepWithNext = True
                flow.append(KeepTogether(block))
            else:
                flow.extend(block)
        else:
            flow.append(Paragraph(inline(element), STYLES['body']))
    return flow


def code_flow(source, style):
    width = 104 if style == 'code' else 98
    lines = []
    for line in source.expandtabs(4).splitlines():
        lines.extend(textwrap.wrap(line, width, replace_whitespace=False, drop_whitespace=False,
                                   subsequent_indent='    ') or [''])
    return [Preformatted('\n'.join(lines), STYLES[style])]


def footer(canvas, document):
    canvas.setStrokeColor(colors.HexColor('#CEDDE2'))
    canvas.line(16 * mm, 14 * mm, A4[0] - 16 * mm, 14 * mm)
    canvas.setFont('Body', 7)
    canvas.setFillColor(colors.HexColor('#647B87'))
    canvas.drawString(16 * mm, 10 * mm, 'AML assignment 1 | reference draft')
    canvas.drawRightString(A4[0] - 16 * mm, 10 * mm, str(document.page))


def main():
    notebook = nbformat.read(ROOT / 'assignment.ipynb', as_version=4)
    html, _ = HTMLExporter(template_name='lab', embed_images=True).from_notebook_node(notebook)
    (ROOT / 'assignment.html').write_text(html)
    flow = []
    for cell in notebook.cells:
        if cell.cell_type == 'markdown':
            if cell.source.startswith('# Part A - typed theory supplement'):
                flow.append(PageBreak())
            flow.extend(markdown_flow(cell.source, cell.get('attachments', {})))
        elif cell.cell_type == 'code':
            flow.extend(code_flow(cell.source, 'code'))
            for output in cell.get('outputs', []):
                assert output.output_type != 'error', 'Refusing to export a failed notebook.'
                if output.output_type == 'stream':
                    flow.extend(code_flow(output.text, 'output'))
                else:
                    data = output.get('data', {})
                    if 'image/png' in data:
                        image = Image(BytesIO(base64.b64decode(data['image/png'])))
                        scale = min(WIDTH / image.imageWidth, 180 * mm / image.imageHeight, 1)
                        image.drawWidth, image.drawHeight = image.imageWidth * scale, image.imageHeight * scale
                        flow.extend([image, Spacer(1, 8)])
                    elif 'text/markdown' in data:
                        flow.extend(markdown_flow(data['text/markdown']))
                    elif 'text/plain' in data:
                        flow.extend(code_flow(data['text/plain'], 'output'))
            flow.append(Spacer(1, 5))
    doc = SimpleDocTemplate(str(ROOT / 'assignment.pdf'), pagesize=A4, leftMargin=16 * mm,
                            rightMargin=16 * mm, topMargin=16 * mm, bottomMargin=19 * mm,
                            title='Advanced Machine Learning - assignment 1 (reference draft)',
                            author='Yernur Kazhyakpar')
    doc.build(flow, onFirstPage=footer, onLaterPages=footer)
    print('Exported the executed notebook to assignment.html and assignment.pdf')


if __name__ == '__main__':
    main()
