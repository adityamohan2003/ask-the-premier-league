"""
ingest.py - the data pipeline. Run it once:  python -m app.ingest

Steps:
1. Read the real 2024/25 Premier League results (JSON from openfootball).
2. Clean them and load them into a SQLite table called `matches`.
3. Create a VIEW called `team_results` (one row per team per match) which
   makes questions like "how many points did Arsenal get?" easy to write in SQL.
4. Turn every match into a short text "match report" and add the
   hand-written documents in data/docs/.
5. Embed all the text (turn it into vectors) and store it in Chroma,
   a vector database, so we can do semantic search (the "R" in RAG).
"""

import json
import sqlite3
from datetime import date

from app.config import CHROMA_DIR, DB_PATH, DOCS_DIR, RAW_DATA_FILE, SEASON
from app.logging_setup import setup_logging
from app.teams import clean_team_name

logger = setup_logging()


# ---------------------------------------------------------------------------
# Step 1 + 2: load and clean the match results
# ---------------------------------------------------------------------------
def load_matches() -> list[dict]:
    """Read the raw JSON file and return a clean list of match dictionaries."""
    with open(RAW_DATA_FILE, encoding="utf-8") as f:
        raw = json.load(f)

    matches = []
    for i, m in enumerate(raw["matches"], start=1):
        home_goals, away_goals = m["score"]["ft"]          # full-time score
        # Half-time score. The source leaves it out for 0-0 games,
        # and a 0-0 game must also have been 0-0 at half-time.
        if "ht" in m["score"]:
            ht_home, ht_away = m["score"]["ht"]
        elif home_goals == 0 and away_goals == 0:
            ht_home, ht_away = 0, 0
        else:
            ht_home, ht_away = None, None                  # unknown -> NULL in SQL

        if home_goals > away_goals:
            result = "H"      # home win
        elif home_goals < away_goals:
            result = "A"      # away win
        else:
            result = "D"      # draw

        matches.append({
            "match_id": i,
            "season": SEASON,
            "matchday": int(m["round"].replace("Matchday", "").strip()),
            "match_date": m["date"],                       # 'YYYY-MM-DD' text
            "kickoff": m.get("time"),
            "home_team": clean_team_name(m["team1"]),
            "away_team": clean_team_name(m["team2"]),
            "home_goals": home_goals,
            "away_goals": away_goals,
            "ht_home_goals": ht_home,
            "ht_away_goals": ht_away,
            "result": result,
        })
    logger.info("Loaded %d matches from %s", len(matches), RAW_DATA_FILE.name)
    return matches


def build_database(matches: list[dict]) -> None:
    """Create the SQLite database from scratch."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()                 # start fresh every time (idempotent pipeline)

    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE matches (
            match_id      INTEGER PRIMARY KEY,
            season        TEXT    NOT NULL,
            matchday      INTEGER NOT NULL,   -- 1 to 38
            match_date    TEXT    NOT NULL,   -- 'YYYY-MM-DD'
            kickoff       TEXT,               -- 'HH:MM' UK time
            home_team     TEXT    NOT NULL,
            away_team     TEXT    NOT NULL,
            home_goals    INTEGER NOT NULL,   -- full-time
            away_goals    INTEGER NOT NULL,
            ht_home_goals INTEGER,            -- half-time (can be NULL)
            ht_away_goals INTEGER,
            result        TEXT    NOT NULL CHECK (result IN ('H', 'D', 'A'))
        )
    """)
    # executemany + "?" placeholders = parameterised SQL (safe from SQL injection).
    conn.executemany("""
        INSERT INTO matches VALUES (:match_id, :season, :matchday, :match_date, :kickoff,
            :home_team, :away_team, :home_goals, :away_goals,
            :ht_home_goals, :ht_away_goals, :result)
    """, matches)

    # A VIEW is a saved query that behaves like a table.
    # Each match appears twice: once from the home team's side, once from the away side.
    # UNION ALL stacks the two SELECTs on top of each other.
    conn.execute("""
        CREATE VIEW team_results AS
        SELECT match_id, season, matchday, match_date,
               home_team AS team, away_team AS opponent, 'home' AS venue,
               home_goals AS goals_for, away_goals AS goals_against,
               CASE result WHEN 'H' THEN 'W' WHEN 'D' THEN 'D' ELSE 'L' END AS outcome,
               CASE result WHEN 'H' THEN 3   WHEN 'D' THEN 1   ELSE 0   END AS points
        FROM matches
        UNION ALL
        SELECT match_id, season, matchday, match_date,
               away_team, home_team, 'away',
               away_goals, home_goals,
               CASE result WHEN 'A' THEN 'W' WHEN 'D' THEN 'D' ELSE 'L' END,
               CASE result WHEN 'A' THEN 3   WHEN 'D' THEN 1   ELSE 0   END
        FROM matches
    """)
    conn.commit()
    count = conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
    conn.close()
    logger.info("Built SQLite database %s with %d matches", DB_PATH.name, count)


# ---------------------------------------------------------------------------
# Step 4: build text documents for RAG
# ---------------------------------------------------------------------------
def describe_match(m: dict) -> str:
    """Write a short, factual match report from the numbers (no LLM involved)."""
    home, away = m["home_team"], m["away_team"]
    hg, ag = m["home_goals"], m["away_goals"]
    nice_date = date.fromisoformat(m["match_date"]).strftime("%d %B %Y")

    lines = [
        f"{home} {hg}-{ag} {away}.",
        f"Premier League {m['season']}, matchday {m['matchday']}, played on {nice_date} "
        f"at {home}'s home ground.",
    ]

    if m["result"] == "D":
        lines.append("The match ended in a draw." if hg else "The match was a goalless draw.")
        winner = loser = None
    else:
        winner, loser = (home, away) if m["result"] == "H" else (away, home)
        lines.append(f"{winner} won{' away from home' if winner == away else ' at home'}.")

    # Use the half-time score to describe how the game went.
    if m["ht_home_goals"] is not None:
        hth, hta = m["ht_home_goals"], m["ht_away_goals"]
        lines.append(f"Half-time score: {home} {hth}-{hta} {away}.")
        ht_leader = home if hth > hta else away if hta > hth else None
        if winner and ht_leader and ht_leader != winner:
            lines.append(f"{winner} came from behind to win after trailing at half-time.")
        elif winner is None and ht_leader:
            lines.append(f"{ht_leader} led at half-time but could not hold on and the game was drawn.")
        elif winner and ht_leader == winner:
            lines.append(f"{winner} led at half-time and held on to win.")
        elif winner and ht_leader is None:
            lines.append(f"It was level at half-time and {winner} won it in the second half.")

    total = hg + ag
    if total >= 6:
        lines.append(f"It was a high-scoring game with {total} goals.")
    if winner and abs(hg - ag) >= 4:
        lines.append(f"It was a heavy defeat for {loser}, who lost by {abs(hg - ag)} goals.")

    return " ".join(lines)


def build_documents(matches: list[dict]) -> tuple[list[str], list[str], list[dict]]:
    """Return three parallel lists: ids, texts and metadata for the vector store."""
    ids, texts, metadatas = [], [], []

    # (a) one generated report per match
    for m in matches:
        ids.append(f"match-{m['match_id']}")
        texts.append(describe_match(m))
        metadatas.append({
            "source": f"Match report: {m['home_team']} vs {m['away_team']}, {m['match_date']}",
            "type": "match_report",
            "home_team": m["home_team"],
            "away_team": m["away_team"],
            "match_date": m["match_date"],
        })

    # (b) hand-written documents, split into chunks at every "## " heading.
    # Chunking = splitting long text into smaller pieces so each vector has one topic.
    for path in sorted(DOCS_DIR.glob("*.md")):
        sections = path.read_text(encoding="utf-8").split("\n## ")
        for n, section in enumerate(sections):
            section = section.strip()
            if not section or section.startswith("# "):   # skip the page title chunk
                continue
            heading = section.splitlines()[0].strip("# ").strip()
            ids.append(f"{path.stem}-{n}")
            texts.append(section)
            metadatas.append({"source": f"{path.name} > {heading}", "type": "reference"})

    logger.info("Built %d documents for the vector store", len(texts))
    return ids, texts, metadatas


# ---------------------------------------------------------------------------
# Step 5: embed and store in Chroma
# ---------------------------------------------------------------------------
def get_collection(reset: bool = False):
    """Open (or create) the Chroma collection. Imported here so other files stay light."""
    import chromadb
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    if reset:
        try:
            client.delete_collection("pl_docs")
        except Exception:
            pass   # collection did not exist yet: nothing to delete
    # DefaultEmbeddingFunction = the free all-MiniLM-L6-v2 model running locally (ONNX).
    # It turns each text into a list of 384 numbers (a vector).
    # "cosine" means similarity is measured by the angle between vectors.
    return client.get_or_create_collection(
        name="pl_docs",
        embedding_function=DefaultEmbeddingFunction(),
        metadata={"hnsw:space": "cosine"},
    )


def build_vector_store(ids, texts, metadatas) -> None:
    collection = get_collection(reset=True)
    collection.add(ids=ids, documents=texts, metadatas=metadatas)
    logger.info("Stored %d embedded documents in Chroma at %s", collection.count(), CHROMA_DIR)


def main() -> None:
    matches = load_matches()
    build_database(matches)
    build_vector_store(*build_documents(matches))
    logger.info("Ingestion finished.")


if __name__ == "__main__":
    main()
