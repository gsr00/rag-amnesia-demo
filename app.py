import argparse
import json
import os
import re
from dataclasses import dataclass
from typing import List, Tuple

# ----------------------------
# Simple retrieval (keyword overlap)
# ----------------------------

STOPWORDS = {
    "the","a","an","and","or","but","if","then","to","of","in","on","for","with","as","at","by",
    "is","are","was","were","be","been","being","it","this","that","these","those","from","into",
    "you","your","we","our","they","their","can","may","must","should","will","not","do","does",
    "than","when","while","which","what","how","where","who"
}

def normalize(text: str) -> List[str]:
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]

def chunk_text(text: str, max_chars: int = 450) -> List[str]:
    """
    Chunk by paragraphs into buffers up to max_chars.
    Smaller chunks often improve targeted retrieval for 'who/owner' lines.
    """
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: List[str] = []
    buf = ""
    for p in paras:
        if not buf:
            buf = p
        elif len(buf) + 2 + len(p) <= max_chars:
            buf += "\n\n" + p
        else:
            chunks.append(buf)
            buf = p
    if buf:
        chunks.append(buf)
    return chunks

def overlap_score(query: str, chunk: str) -> int:
    q = set(normalize(query))
    c = set(normalize(chunk))
    return len(q.intersection(c))

def retrieve_top_k(query: str, chunks: List[str], k: int = 8) -> List[Tuple[int, int, str]]:
    scored = [(overlap_score(query, ch), idx, ch) for idx, ch in enumerate(chunks)]
    scored.sort(reverse=True, key=lambda x: x[0])
    return scored[:k]

# ----------------------------
# External memory (NOT training)
# ----------------------------

MEMORY_FILE = "memory.json"

def load_memory() -> dict:
    if not os.path.exists(MEMORY_FILE):
        return {}
    with open(MEMORY_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def save_memory(mem: dict) -> None:
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(mem, f, indent=2)

# ----------------------------
# "Model" behaviours
# ----------------------------

def llm_echo(question: str, evidence_text: str) -> str:
    """
    Demonstrates the handoff: if evidence is provided, we can respond grounded-in-evidence.
    This is intentionally not 'smart'—it just echoes evidence.
    """
    if not evidence_text.strip():
        return "I don't have enough evidence to answer that from the provided material."
    preview = evidence_text.strip()
    if len(preview) > 600:
        preview = preview[:600].rstrip() + "\n..."
    return "Answer (using provided evidence):\n" + preview

def llm_extract(question: str, evidence_text: str) -> str:
    """
    Deterministic extractor for simple 'who/owner/responsible' style questions.
    Still proves: no evidence -> no answer; evidence -> answer; remove evidence -> degrade.
    """
    if not evidence_text.strip():
        return "I don't have enough evidence to answer that from the provided material."

    q = question.lower()

    # Target responsibility/ownership phrases, common in policies/handbooks.
    patterns = [
        r"The\s+([A-Z][A-Za-z\s\-]+)\s+has\s+overall\s+responsibility\s+for\s+this\s+Employee\s+Handbook"
        r"overall responsibility.*?(?:is|lies with)\s+([A-Z][A-Za-z &,\-]+)",
        r"([A-Z][A-Za-z &,\-]+)\s+(?:has|have)\s+overall responsibility",
        r"(?:responsible for|responsibility for).*?(?:is|lies with)\s+([A-Z][A-Za-z &,\-]+)",
        r"([A-Z][A-Za-z &,\-]+)\s+is\s+responsible\s+for",
        r"([A-Z][A-Za-z &,\-]+)\s+will\s+be\s+responsible\s+for",
        r"(?:owner|owned by|ownership).*?(?:is|lies with)\s+([A-Z][A-Za-z &,\-]+)",
    ]

    # Prefer running patterns if question is a "who" or implies ownership.
    if q.startswith("who") or "responsib" in q or "owner" in q:
        for pat in patterns:
            m = re.search(pat, evidence_text, flags=re.IGNORECASE | re.DOTALL)
            if m:
                return f"Answer (from evidence): {m.group(1).strip()}"

        # Fallback: return the first line containing "responsib"
        for line in evidence_text.splitlines():
            if "responsib" in line.lower():
                return f"Answer (from evidence line): {line.strip()}"

        return "Not found in the provided evidence."

    # Generic fallback: first 2 sentences
    sentences = re.split(r"(?<=[.!?])\s+", evidence_text.strip())
    return "Answer (from evidence): " + " ".join(sentences[:2]).strip()

# ----------------------------
# Runner
# ----------------------------

@dataclass
class RunConfig:
    use_rag: bool
    use_external_memory: bool
    answer_mode: str
    k: int
    chunk_chars: int

def run_once(question: str, manual_text: str, cfg: RunConfig) -> None:
    chunks = chunk_text(manual_text, max_chars=cfg.chunk_chars)

    evidence = ""
    retrieved: List[Tuple[int, int, str]] = []

    if cfg.use_rag:
        retrieved = retrieve_top_k(question, chunks, k=cfg.k)
        # Critical handoff: pass original text only (not scores)
        evidence = "\n\n---\n\n".join([ch for score, idx, ch in retrieved if score > 0])

    # External memory is optional. It demonstrates persistence OUTSIDE the model.
    mem = load_memory() if cfg.use_external_memory else {}
    if cfg.use_external_memory:
        if evidence.strip():
            mem["last_evidence_for_question"] = {"q": question, "evidence": evidence}
            save_memory(mem)

    print("\n==============================")
    print(f"CONFIG: RAG={cfg.use_rag} | external_memory={cfg.use_external_memory} | answer={cfg.answer_mode} | k={cfg.k} | chunk_chars={cfg.chunk_chars}")
    print("QUESTION:", question)

    if cfg.use_rag:
        print("\n--- Retrieved chunks (selection is ranking) ---")
        for score, idx, ch in retrieved:
            preview = ch.replace("\n", " ")[:160]
            print(f"chunk={idx} score={score} :: {preview}...")

    if cfg.use_external_memory and "last_evidence_for_question" in mem:
        print("\n--- External memory snapshot (NOT training) ---")
        stored = mem["last_evidence_for_question"]
        print("stored_q:", stored.get("q", ""))
        print("stored_evidence_preview:", stored.get("evidence", "")[:160].replace("\n"," ") + "...")

    print("\n--- Handoff to model (text only) ---")
    if evidence.strip():
        print((evidence[:700] + ("..." if len(evidence) > 700 else "")).strip())
    else:
        print("[NO EVIDENCE PROVIDED]")

    print("\n--- Model output ---")
    if cfg.answer_mode == "extract":
        print(llm_extract(question, evidence))
    else:
        print(llm_echo(question, evidence))

def main() -> None:
    parser = argparse.ArgumentParser(description="RAG Amnesia Demo (shows RAG improves answers without any learning/training).")
    parser.add_argument("--mode", choices=["no-rag", "rag"], default="no-rag", help="Toggle retrieval on/off.")
    parser.add_argument("--answer", choices=["echo", "extract"], default="echo", help="Echo evidence or deterministically extract simple answers from evidence.")
    parser.add_argument("--memory", action="store_true", help="Enable external JSON memory (persistence outside the model).")
    parser.add_argument("--k", type=int, default=8, help="Top-K chunks to consider.")
    parser.add_argument("--chunk-chars", type=int, default=450, help="Approx chunk size in characters.")
    args = parser.parse_args()

    if not os.path.exists("manual.txt"):
        raise FileNotFoundError("manual.txt not found in the current directory.")

    with open("manual.txt", "r", encoding="utf-8") as f:
        manual = f.read()

    question = input("Ask a question: ").strip()

    cfg = RunConfig(
        use_rag=(args.mode == "rag"),
        use_external_memory=args.memory,
        answer_mode=args.answer,
        k=args.k,
        chunk_chars=args.chunk_chars,
    )

    run_once(question, manual, cfg)

if __name__ == "__main__":
    main()
