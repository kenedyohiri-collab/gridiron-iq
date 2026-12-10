"""Shared constants for the Gridiron IQ pipeline."""
from datetime import date

SEASON = 2026
HISTORY_SEASONS = list(range(2016, SEASON))  # training years for the ROS model

NFLVERSE = "https://github.com/nflverse/nflverse-data/releases/download"
SOURCES = {
    "weekly": NFLVERSE + "/stats_player/stats_player_week_{season}.parquet",
    "pbp": NFLVERSE + "/pbp/play_by_play_{season}.parquet",
    "games": NFLVERSE + "/schedules/games.parquet",
    "roster": NFLVERSE + "/rosters/roster_{season}.parquet",
    "players": NFLVERSE + "/players/players.parquet",
    "snaps": NFLVERSE + "/snap_counts/snap_counts_{season}.parquet",
    "contracts": NFLVERSE + "/contracts/historical_contracts.parquet",
}

# nflverse team codes -> the dashboard's codes
TEAM_MAP = {"KC": "KAN", "NE": "NWE", "LV": "LVR", "SF": "SFO", "GB": "GNB",
            "TB": "TAM", "NO": "NOR", "LA": "LAR", "STL": "LAR", "SD": "LAC", "OAK": "LVR"}


def team(code):
    return TEAM_MAP.get(code, code) if isinstance(code, str) else code


# raw position -> dashboard position group
POS_GROUP = {
    "QB": "QB", "RB": "RB", "FB": "RB", "HB": "RB", "WR": "WR", "TE": "TE",
    "T": "OL", "OT": "OL", "G": "OL", "OG": "OL", "C": "OL", "OL": "OL",
    "DE": "DL/EDGE", "DT": "DL/EDGE", "NT": "DL/EDGE", "DL": "DL/EDGE", "EDGE": "DL/EDGE",
    "LB": "LB", "ILB": "LB", "MLB": "LB", "OLB": "LB",
    "CB": "DB", "S": "DB", "SS": "DB", "FS": "DB", "DB": "DB", "SAF": "DB",
    "K": "K/ST", "PK": "K/ST", "P": "K/ST", "LS": "K/ST",
}
DEF_GROUPS = ("DL/EDGE", "LB", "DB")
OFF_SKILL = ("QB", "RB", "WR", "TE")

ROSTER_STATUS = {"ACT": "Active", "RES": "Reserve/IR", "DEV": "Practice Squad", "INA": "Active"}

# tiers by grade (same cut points the dashboard already uses)
TIERS = [(92, "All-Pro / Elite Alpha"), (85, "Pro Bowl Impact"), (77, "Quality NFL Starter"),
         (68, "Rotational / Contributor"), (0, "Depth / Developmental")]

# per-group radar layouts (label order matters: the cards read them positionally)
RADAR = {
    "WR": ["Receiving Yds", "Receptions", "Rec TDs", "Yds / Target", "Catch %", "1st Down Rate"],
    "TE": ["Receiving Yds", "Receptions", "Rec TDs", "Yds / Target", "Catch %", "1st Down Rate"],
    "RB": ["Scrimmage Yds", "Total TDs", "Yds / Carry", "Success %", "Receiving Threat", "1st Downs"],
    "QB": ["Pass Yards", "Completion %", "CPOE", "Air Yds/Att", "Ball Security", "Dual-Threat"],
    "K/ST": ["Total Points", "Pts / Game", "FG Made", "FG %", "PAT Made", "PAT %"],
    "DEF": ["Total Tackles", "Sacks", "TFL", "QB Hits", "Pass Defended", "Turnovers (INT+FF)"],
}
HEADLINE = {
    "WR": ["Rec Yds", "Rec", "Rec TD", "Y/R"], "TE": ["Rec Yds", "Rec", "Rec TD", "Y/R"],
    "RB": ["Scrim Yds", "Rush Yds", "Total TD", "Y/A"],
    "QB": ["Pass Yds", "Cmp%", "TD-INT", "EPA/Play"],
    "K/ST": ["Points", "Pts/G", "FGM/A", "XPM/A"],
    "DEF": ["Tackles", "Sacks", "TFL / QBH", "INT / PD"],
}
PROJ = {
    "WR": ["Rec Yds", "Receptions", "Targets", "Rec TDs", "1st Downs", "Scrimmage Yds"],
    "TE": ["Rec Yds", "Receptions", "Targets", "Rec TDs", "1st Downs", "Scrimmage Yds"],
    "RB": ["Scrimmage Yds", "Rush Yds", "Rec Yds", "Total TDs", "Touches", "1st Downs"],
    "QB": ["Pass Yds", "Completions", "Attempts", "Air Yards", "Pass TDs", "Rush Yds"],
    "K/ST": ["Total Points", "FG Made", "FG Attempts", "XP Made"],
    "DEF": ["Total Tackles", "Solo Tackles", "Sacks", "TFL", "QB Hits", "Pass Defended"],
}


def layout(group):
    return "DEF" if group in DEF_GROUPS or group == "OL" else group


def today():
    return date.today()
