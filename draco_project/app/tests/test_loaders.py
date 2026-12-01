from app.common.config import Config
from app.common.loaders import load_dir
from bond import split_text


def test_real_docs_dedupe_and_extract():
    docs = load_dir(Config().docs_dir)
    names = {d.source for d in docs}
    assert len(docs) == 6 and sum(len(d.duplicates) for d in docs) == 2  # Book_1 appears three times
    assert all(len(d.text) > 1000 for d in docs)
    assert len({d.document_id for d in docs}) == len(docs)
    assert any(len(split_text(d.text, 900, 120)) > 20 for d in docs), names
