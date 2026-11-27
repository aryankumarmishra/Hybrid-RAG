from io import BytesIO

import pytest
from docx import Document
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from rag_engine.evaluation import Example, make_sample, retrieval_metrics, token_f1
from rag_engine.generation import Claim, answer, verify
from rag_engine.ingest import InvalidDocument, Passage, chunk, parse
from rag_engine.retrieval import BM25, reciprocal_rank_fusion


def test_parsing_text_csv_markdown():
    assert parse("note.txt", b"  line\r\n next ", 300) == [Passage("line next")]
    assert parse("sheet.csv", b'color,name\nblue,"Box, A"\n', 300)[0] == Passage(
        "color: blue | name: Box, A", section="Row 1"
    )
    assert parse("readme.md", b"# Introduction\n\nHello there.", 300)[0].section == "Introduction"


def test_pdf_page_and_docx():
    pdf = PdfWriter()
    page = pdf.add_blank_page(width=300, height=300)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
    )
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 20 20 Td (Hello PDF) Tj ET")
    page[NameObject("/Contents")] = pdf._add_object(stream)
    data = BytesIO()
    pdf.write(data)
    assert parse("one.pdf", data.getvalue(), 500) == [Passage("Hello PDF", page=1)]
    doc = Document()
    doc.add_paragraph("Hello Word")
    data = BytesIO()
    doc.save(data)
    assert parse("one.docx", data.getvalue(), 500) == [Passage("Hello Word")]


@pytest.mark.parametrize(
    ("name", "raw"),
    [
        ("evil.exe", b"text"),
        ("../evil.txt", b"text"),
        ("wrong.pdf", b"not a PDF"),
        ("empty.txt", b" "),
        ("bad.csv", b"a,b\n1,2,3"),
        ("bad.txt", b"\xff"),
    ],
)
def test_invalid_formats(name, raw):
    with pytest.raises(InvalidDocument):
        parse(name, raw, 200)


def test_overlap_does_not_cross_pages():
    snippets = chunk([Passage("one two three four five six", 2), Passage("other content", 3)], 4, 2)
    assert [(x.page, x.text) for x in snippets] == [
        (2, "one two three four"),
        (2, "three four five six"),
        (3, "other content"),
    ]
    with pytest.raises(ValueError):
        chunk([], 4, 4)


def test_bm25_and_rank_fusion():
    bm25 = BM25({"a": "brown pencil", "b": "clear tape"})
    assert [key for key, _ in bm25.search("clear", 5)] == ["b"]
    assert bm25.search("unseen", 5) == []
    assert reciprocal_rank_fusion(["a", "b", "b"], ["c", "b"], constant=60)[0] == ("b", 2 / 62)
    assert reciprocal_rank_fusion([], []) == []


def test_qdrant_and_reranking(engine):
    data = engine.ingest(
        [
            ("cassette.txt", b"Cassette storage requires a sealed polypropylene case."),
            ("satellite.txt", b"Satellite storage in a hangar uses a humidity monitor."),
        ]
    )
    for mode in ("vector", "hybrid", "bm25"):
        hits = engine.search("cassette storage", mode, 2)["hits"]
        assert hits[0]["document_id"] == data[0]["id"]
    hits = engine.search("cassette storage", "hybrid", 2, True)["hits"]
    assert len(hits) == 1 and hits[0]["reranker_score"] == 4
    assert engine.ingest([("other.txt", b"Cassette storage requires a sealed polypropylene case.")])[0][
        "duplicate"
    ]


def test_failed_vector_write_does_not_replace_document(engine, monkeypatch):
    doc = engine.ingest([("cassette.txt", b"Cassette storage requires a sealed polypropylene case.")])[0]
    original = set(engine.chunks)
    upsert = engine.vectors.upsert

    def fail_after_upsert(*args):
        upsert(*args)
        raise RuntimeError("Interrupted before canonical commit")

    monkeypatch.setattr(engine.vectors, "upsert", fail_after_upsert)
    with pytest.raises(RuntimeError):
        engine.reindex(doc["id"], 4, 1)
    assert list(engine.documents) == [doc["id"]]
    assert set(engine.chunks) == original
    assert {c["id"] for c in engine.search("cassette storage", "vector", 4)["hits"]} == original
    monkeypatch.setattr(engine.vectors, "upsert", upsert)
    engine.reindex(doc["id"], 4, 1)
    assert set(engine.chunks).isdisjoint(original)
    engine.delete(doc["id"])
    assert engine.search("cassette", "hybrid", 2)["hits"] == []


def test_citations_and_abstention(engine):
    engine.ingest([("guide.txt", b"Cassette storage requires a sealed polypropylene case.")])
    output = answer(engine.search("What case does cassette storage require?", "hybrid", 5), engine.settings)
    assert not output["abstained"]
    assert output["claims"][0]["chunk_id"] == output["hits"][0]["id"]
    accepted, rejected = verify(
        [
            Claim(text="Cassette storage requires 25 cases.", source=1, quote=output["answer"]),
            Claim(text="Fabrication", source=9, quote="Not present in source"),
        ],
        output["hits"],
    )
    assert not accepted and len(rejected) == 2
    assert answer(engine.search("When was Titan discovered?", "hybrid", 2), engine.settings)["abstained"]


def test_metrics(engine):
    expected = retrieval_metrics(["x", "a", "b"], {"a": 3, "b": 1}, 3)
    assert expected["precision"] == pytest.approx(2 / 3)
    assert expected["recall"] == 1
    assert expected["mrr"] == 0.5
    assert 0 < expected["ndcg"] < 1
    assert retrieval_metrics([], {}, 3)["recall"] is None
    assert token_f1("A blue blue", "a blue case") == pytest.approx(2 / 3)
    response = {
        "abstained": True,
        "answer": "missing",
        "audit": {"citation_validity": None, "unsupported_claims": 0},
    }
    result = make_sample(engine.settings, [response], [Example("q", "question", reference="Blue box")])
    assert result["offline"]["reference_token_f1"] == 0
    assert result["ragas"] is None
