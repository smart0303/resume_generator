from docx.document import Document as DocumentType
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table, _Cell
from docx.text.paragraph import Paragraph


def iter_document_paragraphs(document: DocumentType):
    """Depth-first paragraph order: body blocks and tables (row-major)."""
    body = document.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, document)
        elif isinstance(child, CT_Tbl):
            table = Table(child, document)
            for row in table.rows:
                for cell in row.cells:
                    yield from iter_cell_paragraphs(cell)


def iter_cell_paragraphs(cell: _Cell):
    for child in cell._tc.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, cell)
        elif isinstance(child, CT_Tbl):
            nested = Table(child, cell)
            for row in nested.rows:
                for c in row.cells:
                    yield from iter_cell_paragraphs(c)
