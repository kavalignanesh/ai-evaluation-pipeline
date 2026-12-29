"""Optional local-only Ollama adapter. No hosted API keys are needed."""
import json
from time import perf_counter
from urllib.error import URLError
from urllib.request import Request, urlopen
from .models import Answer
from .retrieval import Retriever


class OllamaRAG:
    def __init__(self, retriever: Retriever, model: str, version: str = "v2"):
        if not model.strip() or version not in {"v1", "v2"}:
            raise ValueError("A model and valid prompt version are required.")
        self.retriever, self.model, self.version = retriever, model, version

    def answer(self, question: str) -> Answer:
        start = perf_counter()
        docs = self.retriever.search(question)
        if not docs:
            return Answer("I do not have enough information.", (), (), (perf_counter()-start)*1000)
        evidence = "\n".join(f"[{d.id}] {d.text}" for d in docs)
        instruction = ("Answer briefly using only the evidence." if self.version == "v1" else
                       "Answer the exact question using only the evidence. Cite the supporting source IDs.")
        prompt = f"{instruction}\nReturn JSON with answer (string) and sources (array of IDs).\nEvidence:\n{evidence}\nQuestion: {question}"
        request = Request("http://127.0.0.1:11434/api/generate",
                          data=json.dumps({"model": self.model, "prompt": prompt, "stream": False,
                                           "format": "json", "options": {"temperature": 0}}).encode(),
                          headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=120) as response:
                payload = json.load(response)
            answer = json.loads(payload["response"])
            text, sources = answer["answer"], answer["sources"]
            if not isinstance(text, str) or not isinstance(sources, list):
                raise ValueError("Invalid Ollama response fields.")
            valid_ids = {d.id for d in docs}
            ids = tuple(s for s in sources if isinstance(s, str) and s in valid_ids)
        except (URLError, OSError, KeyError, TypeError, ValueError) as error:
            raise RuntimeError(f"Local Ollama request failed: {error}") from error
        return Answer(text, ids, tuple(d.text for d in docs), (perf_counter()-start)*1000)
