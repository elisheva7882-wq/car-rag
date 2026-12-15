"""Splits documents into chunks. Each chunk keeps its own text and a copy of the document's metadata."""
from dataclasses import dataclass

from rag.loader import Doc


@dataclass
class Chunk:
    id: str            # "<doc id>#<number>", e.g. "of-210-city#2"
    doc_id: str
    text: str          # the original text, exactly as it will be shown to the model
    meta: dict


def chunk_fixed(doc: Doc, size: int = 350, overlap: int = 50) -> list[Chunk]:
    """Baseline: cut every `size` characters, with `overlap` characters repeated between neighbours."""
    chunks = []
    step = size - overlap
    for start in range(0, max(len(doc.text), 1), step):
        piece = doc.text[start:start + size]
        if piece.strip():
            chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, piece, dict(doc.meta)))
        if start + size >= len(doc.text):
            break
    return chunks


def chunk_by_headings(doc: Doc) -> list[Chunk]:
    lines = doc.text.splitlines()

    title = doc.meta.get("title", doc.id)

    chunks = []
    current_section = title
    current_lines = []

    for line in lines:
        if line.startswith("# ") and not line.startswith("## "):
            continue

        if line.startswith("## "):
            if current_lines:
                if current_section == title:
                    text = title + "\n" + "\n".join(current_lines)
                else:
                    text = f"{title} › {current_section}\n" + "\n".join(current_lines)

                meta = dict(doc.meta)
                meta["section"] = current_section

                chunks.append(
                    Chunk(f"{doc.id}#{len(chunks)}", doc.id, text, meta)
                )

            current_section = line[3:].strip()
            current_lines = []
            continue
        

        current_lines.append(line)
    if current_lines:
        if current_section == title:
            text = title + "\n" + "\n".join(current_lines)
        else:
            text = f"{title} › {current_section}\n" + "\n".join(current_lines)

        meta = dict(doc.meta)
        meta["section"] = current_section

        chunks.append(
            Chunk(f"{doc.id}#{len(chunks)}", doc.id, text, meta)
        )

    return chunks
   
