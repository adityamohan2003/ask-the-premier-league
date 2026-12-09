"""
sql_tool.py - Tool 1: run SQL safely on the matches database.

The LLM writes the SQL, but we NEVER trust it blindly. Three layers of defence:
  1. validate_sql()  - text checks: one statement, must be SELECT, no write keywords.
  2. read-only connection - SQLite itself refuses to change anything.
  3. limits - at most MAX_SQL_ROWS rows, and long-running queries are stopped.
"Defence in depth": if one layer has a bug, the next one still protects the data.
"""

import re
import sqlite3

from app.config import DB_PATH, MAX_SQL_ROWS

# Words that could change data or the database. Matched as whole words only.
FORBIDDEN_KEYWORDS = [
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE", "REPLACE",
    "ATTACH", "DETACH", "PRAGMA", "VACUUM", "TRUNCATE", "GRANT", "REVOKE",
]

# A description of the data, given to the LLM so it can write correct SQL.
SCHEMA_DESCRIPTION = """
Table matches (one row per match, Premier League 2024/25, 380 rows):
  match_id INTEGER, season TEXT ('2024/25'), matchday INTEGER (1-38),
  match_date TEXT ('YYYY-MM-DD'), kickoff TEXT ('HH:MM'),
  home_team TEXT, away_team TEXT,
  home_goals INTEGER, away_goals INTEGER          -- full-time score
  ht_home_goals INTEGER, ht_away_goals INTEGER    -- half-time score
  result TEXT ('H' = home win, 'D' = draw, 'A' = away win)

View team_results (two rows per match, one for each team; use it for league tables, points, wins):
  match_id, season, matchday, match_date,
  team TEXT, opponent TEXT, venue TEXT ('home' or 'away'),
  goals_for INTEGER, goals_against INTEGER,
  outcome TEXT ('W', 'D', 'L'), points INTEGER (3, 1 or 0)
""".strip()


class UnsafeSQLError(ValueError):
    """Raised when generated SQL breaks one of our rules."""


def clean_sql(text: str) -> str:
    """LLMs often wrap SQL in ```sql ... ``` fences. Remove them and extra spaces."""
    text = text.strip()
    text = re.sub(r"^```(?:sql)?", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text).strip()
    return text


def validate_sql(sql: str) -> str:
    """Return the SQL if it is safe, otherwise raise UnsafeSQLError."""
    sql = clean_sql(sql)
    if not sql:
        raise UnsafeSQLError("Empty query.")

    # Allow one optional semicolon at the very end, but no others
    # (a second statement could be "; DROP TABLE matches").
    if sql.endswith(";"):
        sql = sql[:-1].strip()
    if ";" in sql:
        raise UnsafeSQLError("Only one SQL statement is allowed.")

    # Remove text inside quotes before checking keywords, so a team name
    # in quotes can never trigger (or hide) a keyword.
    without_strings = re.sub(r"'[^']*'", "''", sql)
    upper = without_strings.upper()

    if not (upper.startswith("SELECT") or upper.startswith("WITH")):
        raise UnsafeSQLError("Only SELECT queries are allowed.")
    for word in FORBIDDEN_KEYWORDS:
        if re.search(rf"\b{word}\b", upper):
            raise UnsafeSQLError(f"Keyword {word} is not allowed (read-only access).")
    return sql


def run_sql(sql: str) -> tuple[list[str], list[tuple]]:
    """Validate and run a query. Returns (column_names, rows)."""
    safe_sql = validate_sql(sql)

    # mode=ro opens the file read-only: even a query that slipped past
    # validate_sql() could not modify the database.
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    try:
        # Stop any query that runs too long (SQLite calls this function every
        # 10,000 steps; returning 1 cancels the query). Protects against
        # accidental huge joins.
        steps = {"count": 0}

        def too_long() -> int:
            steps["count"] += 1
            return 1 if steps["count"] > 1000 else 0

        conn.set_progress_handler(too_long, 10_000)

        cursor = conn.execute(safe_sql)
        columns = [col[0] for col in cursor.description]
        rows = cursor.fetchmany(MAX_SQL_ROWS)      # cap the number of rows
        return columns, rows
    finally:
        conn.close()                               # always close, even after an error


def format_rows(columns: list[str], rows: list[tuple]) -> str:
    """Turn query results into a small text table the LLM can read."""
    if not rows:
        return "(no rows)"
    lines = [" | ".join(columns)]
    for row in rows:
        lines.append(" | ".join(str(value) for value in row))
    return "\n".join(lines)
