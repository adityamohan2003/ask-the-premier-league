"""
rag_tool.py - Tool 2: find relevant documents (the "Retrieval" in RAG).

How it works:
  1. The question is turned into a vector (embedding) by the same model used at ingest.
  2. Chroma returns the stored documents whose vectors are closest (cosine distance).
  3. If a club is named in the question, we also filter by metadata so only that
     club's match reports are searched ("hybrid" search: meaning + exact filter).
  4. Documents that are too far away are thrown out. If nothing is left,
     the agent says it has no source instead of guessing (anti-hallucination guardrail).
"""

from app.config import RAG_MAX_DISTANCE, RAG_TOP_K
from app.ingest import get_collection
from app.teams import find_teams

_collection = None   # opened once, then reused (opening it is slow)


def _get_collection():
    global _collection
    if _collection is None:
        _collection = get_collection()
    return _collection


def build_team_filter(question: str) -> dict | None:
    """Build a Chroma metadata filter from the clubs named in the question."""
    teams = find_teams(question)
    if len(teams) == 1:
        team = teams[0]
        return {"$or": [{"home_team": team}, {"away_team": team}]}
    if len(teams) >= 2:
        a, b = teams[0], teams[1]
        return {"$or": [
            {"$and": [{"home_team": a}, {"away_team": b}]},
            {"$and": [{"home_team": b}, {"away_team": a}]},
        ]}
    return None   # no club named: search everything


def retrieve(question: str) -> list[dict]:
    """Return a list of {'text', 'source', 'distance'} dictionaries, best first."""
    collection = _get_collection()
    team_filter = build_team_filter(question)

    results = collection.query(query_texts=[question], n_results=RAG_TOP_K, where=team_filter)
    # Chroma returns lists of lists (one inner list per question); we asked one question.
    docs = []
    for text, meta, distance in zip(results["documents"][0], results["metadatas"][0],
                                    results["distances"][0]):
        docs.append({"text": text, "source": meta["source"], "distance": round(distance, 3)})

    # A metadata filter already guarantees the documents are about the named clubs,
    # so we only apply the distance threshold when there is no filter.
    if team_filter is None:
        docs = [d for d in docs if d["distance"] <= RAG_MAX_DISTANCE]
    return docs
