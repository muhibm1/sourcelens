"""Turn about 200 Drive files into real PDFs and load what text extraction gets back from them.

Company files are often PDFs, and text pulled out of a PDF is messier than the original: lines
wrap mid sentence, every page repeats a header and a footer, and words break across lines. The
benchmark ships only clean text, so this step makes that mess for a fixed set of Drive files
(those whose SHA-256 of 'pdf:<id>' is divisible by 125), renders each to PDF, extracts it with
pdftotext, and replaces that document's passages with the extracted text. Permissions do not
change: the document id is the same.

Usage: python -m permsearch.pdfs <documents.parquet> <work dir> <postgres url>
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path


def chosen(doc_id: str, source: str) -> bool:
    """The fixed rule for which Drive files become PDFs."""
    return (
        source == "google_drive" and int(hashlib.sha256(f"pdf:{doc_id}".encode()).hexdigest(), 16) % 125 == 0
    )


def render(title: str, content: str, path: Path) -> None:
    """Write one PDF: title, body text, a header and a page number on every page."""
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    def page(canvas, doc):
        """Repeat the company header and the page number on each page."""
        canvas.setFont("Helvetica", 8)
        canvas.drawString(54, 760, "Redwood Inference  |  Internal")
        canvas.drawString(520, 30, f"Page {doc.page}")

    styles = getSampleStyleSheet()
    esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")  # noqa: E731
    story = [Paragraph(esc(title), styles["Title"]), Spacer(1, 8)]
    for para in content.replace("\\n", "\n").split("\n\n"):
        if para.strip():
            story += [Paragraph(esc(para).replace("\n", "<br/>"), styles["BodyText"]), Spacer(1, 4)]
    SimpleDocTemplate(str(path), pagesize=letter).build(story, onFirstPage=page, onLaterPages=page)


def extract(path: Path) -> str:
    """Text as pdftotext returns it, page breaks and all."""
    return subprocess.run(["pdftotext", str(path), "-"], capture_output=True, text=True, check=True).stdout


def main() -> None:
    """Render, extract and reload the chosen Drive files."""
    import psycopg
    import pyarrow.parquet as pq

    from .chunk import chunk
    from .derive import UniqueIds

    parquet, work, url = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    work.mkdir(parents=True, exist_ok=True)
    uid = UniqueIds()
    done = 0
    with psycopg.connect(url) as conn, conn.cursor() as cur:
        for batch in pq.ParquetFile(parquet).iter_batches(
            batch_size=20000, columns=["doc_id", "source_type", "title", "content"]
        ):
            for d, s, t, c in zip(*(batch.column(i).to_pylist() for i in range(4)), strict=True):
                d = uid(d)
                if not chosen(d, s):
                    continue
                pdf = work / f"{d}.pdf"
                render(t, c or "", pdf)
                text = extract(pdf).replace("\x00", "")
                cur.execute("DELETE FROM ps.passages WHERE doc_id = %s", (d,))
                for i, (sec, body) in enumerate(chunk(text)):
                    cur.execute(
                        "INSERT INTO ps.passages (doc_id, ord, level, section, body, title) VALUES (%s,%s,'body',%s,%s,%s)",  # noqa: E501
                        (d, i, sec, body, t),
                    )
                cur.execute("UPDATE ps.documents SET source = 'google_drive_pdf' WHERE doc_id = %s", (d,))
                done += 1
    print(done, "Drive files rendered to PDF and reloaded from extracted text")


if __name__ == "__main__":
    main()
