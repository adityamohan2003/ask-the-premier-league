"""
teams.py - the 20 club names, plus common nicknames.

The database stores one official name per club (e.g. "Manchester City").
People type "Man City" or "City", so we map nicknames to the official name.
This is used to filter the vector search (see rag_tool.py) and is also
shown to the LLM so it writes SQL with the exact names.
"""

# Official names exactly as stored in the database.
TEAMS = [
    "AFC Bournemouth", "Arsenal", "Aston Villa", "Brentford",
    "Brighton & Hove Albion", "Chelsea", "Crystal Palace", "Everton",
    "Fulham", "Ipswich Town", "Leicester City", "Liverpool",
    "Manchester City", "Manchester United", "Newcastle United",
    "Nottingham Forest", "Southampton", "Tottenham Hotspur",
    "West Ham United", "Wolverhampton Wanderers",
]

# Nickname (lower case) -> official name.
ALIASES = {
    "bournemouth": "AFC Bournemouth",
    "arsenal": "Arsenal",
    "villa": "Aston Villa", "aston villa": "Aston Villa",
    "brentford": "Brentford",
    "brighton": "Brighton & Hove Albion",
    "chelsea": "Chelsea",
    "palace": "Crystal Palace", "crystal palace": "Crystal Palace",
    "everton": "Everton",
    "fulham": "Fulham",
    "ipswich": "Ipswich Town",
    "leicester": "Leicester City",
    "liverpool": "Liverpool",
    "man city": "Manchester City", "manchester city": "Manchester City",
    "man utd": "Manchester United", "man united": "Manchester United",
    "manchester united": "Manchester United",
    "newcastle": "Newcastle United",
    "forest": "Nottingham Forest", "nottingham forest": "Nottingham Forest",
    "southampton": "Southampton",
    "spurs": "Tottenham Hotspur", "tottenham": "Tottenham Hotspur",
    "west ham": "West Ham United",
    "wolves": "Wolverhampton Wanderers", "wolverhampton": "Wolverhampton Wanderers",
}


def clean_team_name(raw_name: str) -> str:
    """Turn the raw data name into our official name, e.g. 'Arsenal FC' -> 'Arsenal'."""
    name = raw_name.strip()
    if name.endswith(" FC"):
        name = name[: -len(" FC")]   # cut off the last 3 characters
    return name


def find_teams(text: str) -> list[str]:
    """Return the official names of every club mentioned in `text` (no duplicates)."""
    text = text.lower()
    found = []
    # Check longer nicknames first, so "man city" wins over a shorter match.
    for alias in sorted(ALIASES, key=len, reverse=True):
        if alias in text:
            official = ALIASES[alias]
            if official not in found:
                found.append(official)
    return found
