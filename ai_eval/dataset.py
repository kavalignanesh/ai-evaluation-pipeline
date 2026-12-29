"""Read bundled or custom evaluation data with validation."""
import json
from pathlib import Path
from .models import Case, Document

DATA_DIR = Path(__file__).parent / "data"


def load_documents(path: Path = DATA_DIR / "corpus.json") -> list[Document]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    documents = [Document(**row) for row in rows]
    if not documents or any(not d.id.strip() or not d.text.strip() for d in documents):
        raise ValueError("Documents must have nonempty IDs and text.")
    if len({d.id for d in documents}) != len(documents):
        raise ValueError("Document IDs must be unique.")
    return documents


def load_cases(path: Path = DATA_DIR / "cases.jsonl") -> list[Case]:
    rows = Path(path).read_text(encoding="utf-8").splitlines()
    cases = [Case(**json.loads(line)) for line in rows if line.strip()]
    if not cases or any(not all((c.id.strip(), c.question.strip(), c.expected_answer.strip(), c.source_id.strip())) for c in cases):
        raise ValueError("Cases must contain nonempty fields.")
    if len({c.id for c in cases}) != len(cases):
        raise ValueError("Case IDs must be unique.")
    return cases


def validate_sources(cases: list[Case], documents: list[Document]) -> None:
    known = {d.id for d in documents}
    missing = sorted({c.source_id for c in cases} - known)
    if missing:
        raise ValueError(f"Unknown source IDs: {', '.join(missing)}")
