"""Answers a question from the retrieved chunks, as a Pydantic object with citations."""
from pydantic import BaseModel, Field

from rag.chunking import Chunk
from google import genai
from google.genai import types
from types import SimpleNamespace


MODEL = "gemini-3.8-flash"

SYSTEM = """אתה עונה על שאלות של לקוחות חברת הרכב "אופק רכב".
ענה רק על סמך הקטעים שבתוך <chunk>. אל תשתמש בידע כללי.
לכל טענה בתשובה, הוסף ציטוט: מזהה הקטע וציטוט מדויק מתוכו, מילה במילה.
אם הקטעים לא מספיקים כדי לענות, החזר insufficient_context=true, בלי ציטוטים.
ענה בעברית, במשפטים קצרים."""


class Citation(BaseModel):
    chunk_id: str = Field(description="The chunk id, exactly as it appears in <chunk id=...>")
    quote: str = Field(description="An exact quote from that chunk, word for word")


class Answer(BaseModel):
    answer: str
    citations: list[Citation]
    insufficient_context: bool


def build_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(f'<chunk id="{c.id}">\n{c.text}\n</chunk>' for c in chunks)



def ask(question: str, chunks: list[Chunk], client=None) -> tuple[Answer, object]:
    """Returns the parsed Answer and token usage. Uses Gemini API."""

    if client is None:
        client = genai.Client(
    http_options={"timeout": 30000}
)

    response = client.models.generate_content(
        model=MODEL,
        contents=f"{SYSTEM}\n\n{build_context(chunks)}\n\nשאלה: {question}",
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=Answer,
            max_output_tokens=4000,
        ),
    )

    parsed_answer = response.parsed
    if parsed_answer is None:
        parsed_answer = Answer.model_validate_json(response.text)

    usage = SimpleNamespace(
        input_tokens=response.usage_metadata.prompt_token_count,
        output_tokens=response.usage_metadata.candidates_token_count,
    )

    return parsed_answer, usage



def verify_citations(answer: Answer, chunks: list[Chunk]) -> list[Citation]:
    
    chunks_by_id = {chunk.id: chunk for chunk in chunks}
    bad_citations = []

    for citation in answer.citations:
        chunk = chunks_by_id.get(citation.chunk_id)

        if chunk is None:
            bad_citations.append(citation)
            continue

        if citation.quote not in chunk.text:
            bad_citations.append(citation)

    return bad_citations

