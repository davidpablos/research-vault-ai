"""Tests for PDF ingestion (`pypdf`) and idea extraction (`summarize_document`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import frontmatter
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from rva.config import CorpusProfile
from rva.ingest import extract_markdown_from_pdf, ingest_target, summarize_document
from rva.llm import LLMResponse
from rva.schemas import Citation, Finding, ResearchBrief, SourceAnalysis


def _write_minimal_text_pdf(path: Path, pages: list[str], title: str = "Sample Notes") -> None:
    """Create a valid minimal PDF with extractable text using only pypdf (no extra deps)."""
    writer = PdfWriter()
    writer.add_metadata({"/Title": title})

    for page_text in pages:
        page = writer.add_blank_page(width=612, height=792)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        font_ref = writer._add_object(font)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        escaped = page_text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1"))
        stream_ref = writer._add_object(stream)
        page[NameObject("/Contents")] = stream_ref

    with path.open("wb") as fh:
        writer.write(fh)


class _FakePdfSummaryLLM:
    def generate_structured(self, *, schema, prompt: str, **kwargs: Any):
        quote = "PostgreSQL pgvector uses HNSW indexes for cosine similarity search."
        if schema is SourceAnalysis:
            return (
                SourceAnalysis(
                    relevant=True,
                    findings=[
                        Finding(
                            claim="pgvector accelerates cosine similarity retrieval via HNSW indexes.",
                            citation=Citation(
                                source_ref="pgvector-paper",
                                section_heading="Página 1",
                                verbatim_quote=quote,
                            ),
                        )
                    ],
                    injection_suspected=False,
                ),
                LLMResponse(text="{}", model="fake-llm"),
            )
        if schema is ResearchBrief:
            cit = Citation(
                source_ref="pgvector-paper",
                section_heading="Página 1",
                verbatim_quote=quote,
            )
            return (
                ResearchBrief(
                    question="Extrae las ideas más importantes",
                    executive_summary="El PDF explica cómo pgvector acelera búsquedas vectoriales con HNSW.",
                    findings=[Finding(claim="pgvector usa índices HNSW para coseno.", citation=cit)],
                    caveats=["Documento de ejemplo de 2 páginas."],
                    citations=[cit],
                    uncertainties_or_gaps=["Faltan métricas de memoria en 1M de vectores."],
                ),
                LLMResponse(text="{}", model="fake-llm"),
            )
        raise AssertionError(schema)


async def test_pdf_ingest_and_summarize_end_to_end(tmp_path: Path) -> None:
    pdf_file = tmp_path / "pgvector-paper.pdf"
    _write_minimal_text_pdf(
        pdf_file,
        pages=[
            "PostgreSQL pgvector uses HNSW indexes for cosine similarity search.",
            "Hybrid retrieval fuses lexical tsvector with vector search using RRF.",
        ],
        title="PostgreSQL pgvector Guide",
    )

    title, md = extract_markdown_from_pdf(pdf_file)
    assert title == "PostgreSQL pgvector Guide"
    assert "## Página 1" in md
    assert "## Página 2" in md
    assert "HNSW indexes" in md

    corpus = CorpusProfile(
        name="pdf-test",
        write_root=tmp_path / "vault",
        read_roots=(),
        state_dir=tmp_path / "state",
    )
    ingested = await ingest_target(str(pdf_file), corpus, topic="databases")
    assert ingested.is_file()
    post = frontmatter.load(ingested)
    assert post.metadata["status"] == "draft"
    assert post.metadata["trust"] == "untrusted"
    assert post.metadata["provenance"] == "imported"

    res = await summarize_document(
        str(pdf_file),
        corpus,
        _FakePdfSummaryLLM(),
        topic="databases",
    )
    assert res.brief_path.is_file()
    assert res.verification.passed is True
    assert res.verification.validity_pct == 100.0
    assert res.injection_suspected is False


def test_empty_pdf_raises_clear_error(tmp_path: Path) -> None:
    empty_pdf = tmp_path / "scanned.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    with empty_pdf.open("wb") as fh:
        writer.write(fh)

    with pytest.raises(ValueError, match="No extractable text"):
        extract_markdown_from_pdf(empty_pdf)
