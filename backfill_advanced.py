"""Historical ESPN collector for NFL, NHL, NCAAF, NCAAB and NBA.

Preserves verified games, existing caches and checkpoints.
Separates game matching from advanced-statistics coverage.
Never invents missing statistics.
"""

import argparse
import json
import time
import random
import zipfile
import math

from pathlib import Path
from collections import defaultdict, Counter
from functools import lru_cache

import pandas as pd
import requests

from phase7_permanent_fix import game_rows
from update_advanced import (
    LEAGUES,
    FIELDS,
    WINDOWS,
    clean,
    match,
    metrics,
    number,
    extract_boxes,
    get as provider_get,
)

from update_data import atomic


ROOT = Path(__file__).resolve().parent
FOCUSED_REPAIR = False
REFRESH_INCOMPLETE = False

SPORTS = [
    "nfl",
    "nhl",
    "ncaaf",
    "ncaab",
    "nba",
]

METRIC_FIELDS = [
    "offensive_efficiency",
    "defensive_efficiency",
    "pace",
    "team_rating",
]


# ============================================================
# API REQUESTS
# ============================================================

def get(league, endpoint, **params):

    for attempt in range(6):

        try:
            return provider_get(
                league,
                endpoint,
                **params,
            )

        except PermissionError:
            raise

        except (
            requests.RequestException,
            ValueError,
        ) as exc:

            response = getattr(exc, "response", None)

            status = (
                response.status_code
                if response is not None
                else None
            )

            if status is not None and status not in (
                408, 429, 500, 502, 503, 504
            ):
                raise

            if attempt == 5:
                raise

            delay = min(
                60,
                2 ** (attempt + 1),
            ) + random.random()

            if response is not None:

                try:
                    delay = max(
                        delay,
                        float(
                            response.headers.get(
                                "Retry-After", 0
                            )
                        ),
                    )
                except ValueError:
                    pass

            print(
                f"API retry {attempt + 1}/5 "
                f"in {delay:.1f}s: {exc}",
                flush=True,
            )

            time.sleep(delay)


# ============================================================
# CACHE HELPERS
# ============================================================

def read_json(path, default):

    if not path.exists():
        return default

    return json.loads(path.read_text())


def write_json(path, data):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    atomic(
        path,
        json.dumps(
            data,
            allow_nan=False,
            indent=2,
        ).encode(),
    )


# ============================================================
# TEAM MAPPING
# ============================================================

def load_team_mapping(sport, history):

    valid = (
        set(history.home_team)
        | set(history.away_team)
    )

    groups = defaultdict(set)

    for team in valid:
        groups[clean(team)].add(team)

    teams = {
        key: next(iter(values))
        for key, values in groups.items()
        if len(values) == 1
    }

    idpath = (
        ROOT / "automation_data"
        / f"{sport}_team_ids.json"
    )

    ids = read_json(idpath, {})

    ids = {
        str(key): value
        for key, value in ids.items()
        if value in valid
    }

    aliases = read_json(
        ROOT / "team_aliases.json",
        {},
    ).get(sport, {})

    for alias, target in aliases.items():

        if target not in valid:
            continue

        key = clean(alias)

        if key in groups and groups[key] != {target}:
            continue

        if key in teams and teams[key] != target:
            continue

        teams[key] = target

    return teams, ids


def resolve_team(team, teams, ids):

    mapped = match(team, teams)

    saved = ids.get(
        str(team.get("id", ""))
    )

    if saved and mapped and saved != mapped:
        return None

    return mapped or saved


# ============================================================
# SCOREBOARD
# ============================================================

@lru_cache(maxsize=8)
def get_scoreboard(sport, day):

    params = {
        "dates": day,
        "limit": 1000,
    }

    if sport == "ncaab":
        params["groups"] = 50

    elif sport == "ncaaf":
        params["groups"] = 80

    if sport == "ncaaf":
        return college_scoreboard(day)

    board = get(
        LEAGUES[sport],
        "scoreboard",
        **params,
    )

    if not isinstance(
        board.get("events"), list
    ):
        raise ValueError(
            "Invalid ESPN scoreboard"
        )

    return board["events"]


@lru_cache(maxsize=16)
def college_scoreboard(day, expanded=False):
    # Query separate conference boards to avoid relying on aggregate board limits.
    groups = (80, 81, None)
    if expanded:
        groups = (1, 4, 5, 8, 9, 12, 15, 17, 18, 37, 151,
                  20, 21, 22, 24, 25, 26, 27, 28, 29, 30, 31,
                  32, 33, 34, 35, 36, 40, 48, 100, 128)
    events = {}
    for group in groups:
        params = dict(dates=day, limit=1000)
        if group is not None:
            params["groups"] = group
        board = get(LEAGUES["ncaaf"], "scoreboard", **params)
        rows = board.get("events")
        if not isinstance(rows, list):
            raise ValueError("Invalid college scoreboard")
        for event in rows:
            if isinstance(event, dict) and event.get("id"):
                key = str(event["id"])
                if key not in events or (parse_event(events[key]) is None and parse_event(event) is not None):
                    events[key] = event
        print(f"ncaaf board {day} group={group} events={len(rows)} unique={len(events)}", flush=True)
    return list(events.values())


# ============================================================
# EVENT VALIDATION
# ============================================================

@lru_cache(maxsize=128)
def college_team_schedule(team_id, season, sport):
    if sport not in SPORTS:
        raise ValueError(f"Unsupported schedule sport: {sport}")
    # Independent team schedule fallback for games omitted by conference boards.
    try:
        board = get(LEAGUES[sport], f"teams/{team_id}/schedule", season=season)
    except PermissionError:
        raise
    except (requests.RequestException, ValueError) as exc:
        print(f"{sport} schedule unavailable {team_id}/{season}: {exc}", flush=True)
        return []
    rows = board.get("events", [])
    return rows if isinstance(rows, list) else []


@lru_cache(maxsize=16)
def basketball_expanded(day):
    events = {}
    for group in (None, 50, 100, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32):
        params = dict(dates=day, limit=1000)
        if group is not None:
            params["groups"] = group
        try:
            rows = get(LEAGUES["ncaab"], "scoreboard", **params).get("events", [])
        except (requests.RequestException, ValueError) as exc:
            print(f"NCAAB group {group} unavailable: {exc}", flush=True)
            continue
        for event in rows:
            if parse_event(event) is not None:
                events[str(event["id"])] = event
    return list(events.values())


def parse_event(event):

    if not isinstance(event, dict):
        return None

    competitions = event.get("competitions")

    if (
        not isinstance(competitions, list)
        or not competitions
        or not isinstance(competitions[0], dict)
    ):
        return None

    competition = competitions[0]

    status = (
        competition.get("status")
        or event.get("status")
        or {}
    )

    if not (
        status.get("type") or {}
    ).get("completed"):
        return None

    competitors = competition.get("competitors")

    if (
        not isinstance(competitors, list)
        or len(competitors) != 2
    ):
        return None

    for competitor in competitors:

        if not isinstance(competitor, dict):
            return None

        team = competitor.get("team")

        if (
            not isinstance(team, dict)
            or not team.get("id")
        ):
            return None

    if not event.get("id") or not event.get("date"):
        return None

    competitors = sorted(
        competitors,
        key=lambda x: x.get("homeAway") != "home",
    )

    scores = [
        number(c.get("score", {}).get("value") if isinstance(c.get("score"), dict) else c.get("score"))
        for c in competitors
    ]

    if None in scores:
        return None

    return competitors, scores


# ============================================================
# GAME MATCHING
# ============================================================

def match_game(
    competitors,
    scores,
    expected,
    teams,
    ids,
    sport=None,
):

    # Resolve against the historical matchup, not today's franchise name.
    groups = [
        {"washington redskins", "washington football team", "washington commanders"},
        {"saint louis rams", "st louis rams", "los angeles rams"},
        {"oakland raiders", "las vegas raiders", "los angeles raiders"},
        {"san diego chargers", "los angeles chargers"},
        {"new jersey nets", "brooklyn nets"},
        {"seattle supersonics", "oklahoma city thunder"},
        {"new orleans hornets", "new orleans pelicans", "new orleans oklahoma city hornets"},
        {"charlotte bobcats", "charlotte hornets"},
        {"phoenix coyotes", "arizona coyotes"},
        {"utah hockey club", "utah mammoth"},
        {"atlanta thrashers", "winnipeg jets"},
    ]
    if sport in ("ncaaf", "ncaab"):
        groups += [
            {"texas am", "texas a m", "texas a m aggies"},
            {"prairie view am", "prairie view a m", "prairie view a m panthers"},
            {"elon college", "elon", "elon phoenix"},
            {"miami ohio", "miami oh", "miami oh redhawks"},
            {"miami florida", "miami fl", "miami hurricanes"},
            {"grambling", "grambling state", "grambling tigers", "grambling state tigers"},
            {"liu brooklyn", "liu", "long island university", "liu sharks"},
        ]
    if sport in ("ncaaf", "ncaab"):
        groups += [['north dakota state', 'n dakota state', 'north dakota state bison'], ['bethune cookman', 'bethune cookman wildcats'], ['alabama am', 'alabama a m', 'alabama a m bulldogs'], ['florida am', 'florida a m', 'florida a m rattlers'], ['gardner webb', 'gardner webb runnin bulldogs', 'gardner webb bulldogs'], ['sacramento', 'sacramento state', 'sacramento state hornets'], ['e washington', 'eastern washington', 'eastern washington eagles'], ['n carolina a t', 'n carolina at', 'north carolina a t', 'north carolina a t aggies'], ['cal poly s l o', 'cal poly slo', 'cal poly', 'cal poly mustangs'], ['tarleton state', 'tarleton', 'tarleton texans'], ['texas a m commerce', 'texas am commerce', 'east texas a m', 'east texas a m lions', 'texas a m commerce lions'], ['st thomas minn', 'st thomas minnesota', 'st thomas minnesota tommies'], ['miss valley st', 'mississippi valley state', 'mississippi valley state delta devils'], ['s carolina st', 'south carolina state', 'south carolina state bulldogs'], ['n carolina cent', 'north carolina central', 'north carolina central eagles'], ['ark pine bluff', 'arkansas pine bluff', 'arkansas pine bluff golden lions'], ['charl southern', 'charleston southern', 'charleston southern buccaneers'], ['coast carolina', 'coastal carolina', 'coastal carolina chanticleers'], ['central florida', 'ucf', 'ucf knights'], ['prairie view am', 'prairie view a m', 'prairie view panthers'], ['appalachian st', 'appalachian state', 'app state', 'app state mountaineers'], ['cent arkansas', 'central arkansas', 'central arkansas bears'], ['mcneese state', 'mcneese', 'mcneese cowboys'], ['dixie state', 'utah tech', 'dixie state trailblazers', 'utah tech trailblazers']]
    if sport in ("ncaaf", "ncaab"):
        groups += [
            {"morehouse college", "morehouse", "morehouse maroon tigers"},
            {"thomas more college", "thomas more", "thomas more saints"},
            {"central state oh", "central state", "central state marauders"},
            {"dickinson pa", "dickinson", "dickinson red devils"},
            {"texas am", "texas a m", "texas a m aggies"},
        ]
    if sport == "ncaab":
        groups += [
            {"tx arlington", "ut arlington", "ut arlington mavericks"},
            {"sf austin", "stephen f austin", "stephen f austin lumberjacks"},
            {"st francis pa", "saint francis pa", "saint francis red flash", "saint francis red wolves", "st francis red flash"},
            {"st francis ny", "st francis brooklyn", "st francis brooklyn terriers"},
            {"houston baptist", "houston christian", "houston christian huskies", "houston baptist huskies"},
            {"md e shore", "maryland eastern shore", "maryland eastern shore hawks"},
            {"queens nc", "queens university", "queens university royals"},
            {"ut rio grande", "ut rio grande valley", "ut rio grande valley vaqueros"},
            {"iu indy", "iu indianapolis", "iupui", "iu indianapolis jaguars"},
            {"long island", "long island university", "long island university sharks", "liu brooklyn", "liu sharks"},
            {"northwestern st", "northwestern state", "northwestern state demons"},
            {"centenary", "centenary la", "centenary la ladies", "centenary gentlemen"},
            {"texas a m corpus christi", "texas a m corpus christi islanders"},
            {"fair dickinson", "fairleigh dickinson", "fairleigh dickinson knights"},
            {"central connecticut state", "central connecticut", "central connecticut blue devils"},
            {"nc greensboro", "unc greensboro", "unc greensboro spartans"},
            {"nc wilmington", "unc wilmington", "unc wilmington seahawks"},
            {"nicholls state", "nicholls", "nicholls colonels"},
            {"new orleans", "lsu new orleans", "lsu new orleans privateers"},
        ]
    if sport == "ncaab":
        groups += [
            {"tx pan american", "texas pan american", "ut pan american", "utpa", "ut rio grande valley", "ut rio grande", "utrgv"},
            {"southern ind", "southern indiana", "southern indiana screaming eagles"},
            {"st thomas minn", "st thomas minnesota", "saint thomas minnesota", "st thomas tommies", "st thomas minn tommies"},
            {"n dakota state", "north dakota state", "north dakota state bison"},
            {"winston salem rams", "winston salem state", "winston salem state rams"},
            {"cal irvine", "uc irvine", "uc irvine anteaters"},
        ]
    if sport == "ncaab":
        groups += [
            {"uah", "alabama huntsville", "alabama huntsville chargers"},
            {"rochester mi", "rochester christian", "rochester christian warriors"},
            {"dominicancal", "dominican ca", "dominican ca penguins"},
            {"ark monticello", "arkansas monticello", "arkansas monticello boll weevils"},
            {"u of sciences", "university of the sciences", "university of the sciences devils"},
            {"n j i t", "njit", "njit highlanders"},
            {"north carolina state", "nc state", "nc state wolfpack"},
            {"va commonwealth", "vcu", "vcu rams"},
            {"wisc green bay", "green bay", "green bay phoenix"},
            {"detroit", "detroit mercy", "detroit mercy titans"},
        ]
    groups = [{clean(n) for n in group} for group in groups]
    def compatible(team, target):
        if resolve_team(team, teams, ids) == target:
            return True
        name = clean(target)
        display = clean(team.get("displayName"))
        if sport in ("ncaaf", "ncaab"):
            labels = {clean(team.get(k)) for k in ("displayName", "location", "shortDisplayName")}
            mascot = clean(team.get("name", ""))
            if mascot and display.endswith(" " + mascot):
                labels.add(display[:-len(mascot)-1])
            if name in labels and name not in {"", "none"}:
                return True
            return any(name in group and bool(labels & group) for group in groups)
        return any(name in group and display in group for group in groups)

    candidates = []
    for cs, ss in ((competitors, scores), (competitors[::-1], scores[::-1])):
        for signature in expected:
            h, a, hs, aws = signature
            if (ss[0], ss[1]) != (hs, aws):
                continue
            # Lafayette is ambiguous: allow Louisiana only for these documented
            # opponent/score combinations, never as a global school alias.
            louisiana_cases = {
                ("lafayette", "san diego state", 32, 30),
                ("texas am", "lafayette", 45, 21),
                ("miami ohio", "lafayette", 17, 27),
                ("marshall", "lafayette", 21, 36),
            }
            def side_ok(team, target):
                if sport == "ncaaf" and clean(target) == "lafayette" and (
                    clean(h), clean(a), hs, aws
                ) in louisiana_cases:
                    return clean(team.get("displayName", "")) in {
                        "louisiana ragin cajuns", "louisiana lafayette ragin cajuns"
                    }
                return compatible(team, target)
            if side_ok(cs[0]["team"], h) and side_ok(cs[1]["team"], a):
                candidates.append((cs, [h, a], ss, signature))
    # Never select between ambiguous historical matchups.
    return candidates[0] if len(candidates) == 1 else None


# ============================================================
# STATISTICS COMPLETENESS
# ============================================================

def efficiency_complete(game):

    rows = game.get("rows", [])

    return (
        len(rows) == 2
        and all(
            number(row.get("offensive_efficiency"))
            is not None
            and number(row.get("defensive_efficiency"))
            is not None
            for row in rows
        )
    )


def statistics_complete(game):

    rows = game.get("rows", [])

    return (
        efficiency_complete(game)
        and all(
            number(row.get("pace")) is not None
            for row in rows
        )
    )


# ============================================================
# COLLECT VERIFIED GAMES
# ============================================================


@lru_cache(maxsize=2)
def nba_season_rows(season):
    # Independent NBA official team box scores; persist successful downloads.
    path = ROOT / "automation_data" / "nba_official_recovery" / (season + ".json")
    if path.exists():
        return read_json(path, [])
    from nba_api.stats.endpoints import leaguegamefinder
    frames = []
    for kind in ("Regular Season", "Playoffs", "Pre Season", "PlayIn"):
        try:
            frame = leaguegamefinder.LeagueGameFinder(league_id_nullable="00", season_nullable=season, season_type_nullable=kind, timeout=45).get_data_frames()[0]
            frames.extend(json.loads(frame.to_json(orient="records")))
            time.sleep(1)
        except Exception as exc:
            print(f"NBA official {season} {kind}: {exc}", flush=True)
            # Continue to other season types even if one is unsupported.
            continue
    if frames and len({str(r.get("GAME_ID", ""))[:3] for r in frames}) >= 2:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, frames)
    return frames


def nba_official_values(event, competitors, scores, names=None):
    day = pd.Timestamp(event["date"]).normalize().tz_localize(None)
    year = day.year if day.month >= 7 else day.year - 1
    season = f"{year}-{(year+1)%100:02d}"
    rows = nba_season_rows(season)
    groups = defaultdict(dict)
    for row in rows:
        if abs((pd.Timestamp(row["GAME_DATE"]) - day).days) <= 1:
            groups[str(row["GAME_ID"])][str(row["TEAM_ID"])] = row
    aliases = [{"new jersey nets", "brooklyn nets"}, {"seattle supersonics", "oklahoma city thunder"}, {"new orleans hornets", "new orleans pelicans", "new orleans oklahoma city hornets"}, {"charlotte bobcats", "charlotte hornets"}, {"la clippers", "los angeles clippers"}]
    def same(a,b):
        a,b=clean(a).replace("_", " "),clean(b).replace("_", " ")
        return a==b or any(a in g and b in g for g in aliases)
    candidates=[]
    for gid, group in groups.items():
        if len(group)!=2: continue
        pair=list(group.values())
        for ordered in (pair,pair[::-1]):
            if all(same(r["TEAM_NAME"], c["team"].get("displayName") or name) and number(r["PTS"])==score for r,c,score,name in zip(ordered,competitors,scores,names or ["", ""])):
                candidates.append((gid,ordered))
    if len(candidates)!=1: return None
    gid, pair=candidates[0]
    values=[]
    for row, score in zip(pair,scores):
        fga,fta,orb,tov=[number(row.get(k)) for k in ("FGA","FTA","OREB","TOV")]
        if None in (fga,fta,orb,tov) or min(fga,fta,orb,tov)<0: return None
        pace=fga+.44*fta-orb+tov
        if pace<=0: return None
        values.append((100*score/pace,pace))
    return gid,values


# Alternative college providers. Cache successful season downloads only.
@lru_cache(maxsize=4)
def college_rows(sport, year):
    import os
    path = ROOT / 'automation_data' / 'college_provider_recovery' / f'{sport}_{year}.json'
    if path.exists() and not (REFRESH_INCOMPLETE and sport == "ncaab"):
        return read_json(path, [])
    try:
        if sport == 'ncaab':
            from sportsdataverse.mbb import load_mbb_team_boxscore
            frame = load_mbb_team_boxscore(seasons=[year])
            if hasattr(frame, 'to_pandas'):
                frame = frame.to_pandas()
            rows = json.loads(frame.to_json(orient='records', date_format='iso'))
        else:
            # Schedule only; box scores are fetched by ID after exact matching.
            rows = cfbd_schedule(year)
        if rows:
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, rows)
        return rows
    except Exception as exc:
        print(f'{sport} alternative season {year}: {exc}', flush=True)
        return []

@lru_cache(maxsize=4)
def college_index(sport, year):
    grouped = defaultdict(list)
    for row in college_rows(sport, year):
        if sport == 'ncaab':
            gid = row.get('game_id')
            if gid is not None:
                grouped[str(gid)].append(row)
        else:
            gid = row.get('id')
            if gid is not None:
                grouped[str(gid)].extend(row.get('teams') or [])
    return grouped

def cfbd_request(endpoint, params):
    import os
    key = os.getenv('CFBD_API_KEY') or os.getenv('COLLEGE_FOOTBALL_DATA_API_KEY')
    if not key:
        raise ValueError('CFBD_API_KEY is not set in this terminal')
    r = requests.get('https://api.collegefootballdata.com/' + endpoint,
                     params=params, headers={'Authorization':'Bearer '+key}, timeout=60)
    r.raise_for_status()
    rows = r.json()
    if not isinstance(rows, list):
        raise ValueError('Unexpected CFBD response format')
    return rows

@lru_cache(maxsize=4)
def cfbd_schedule(year):
    path = ROOT / 'automation_data' / 'college_provider_recovery' / f'cfbd_schedule_v2_{year}.json'
    if path.exists(): return read_json(path, [])
    rows = {}
    for kind in ('regular', 'postseason'):
        for game in cfbd_request('games', {'year':year, 'seasonType':kind}):
            if game.get('completed') and game.get('id') is not None:
                rows[str(game['id'])] = game
    result = list(rows.values())
    path.parent.mkdir(parents=True, exist_ok=True)
    if result: write_json(path, result)
    return result

@lru_cache(maxsize=256)
def cfbd_box(gid):
    path = ROOT / 'automation_data' / 'college_provider_recovery' / 'cfbd_boxes_v2' / (str(int(gid))+'.json')
    if path.exists() and not REFRESH_INCOMPLETE: return read_json(path, [])
    rows = cfbd_request('games/teams', {'id':int(gid)})
    teams = [t for g in rows if str(g.get('id')) == str(gid) for t in g.get('teams', [])]
    if len(teams)==2 and all(t.get('stats') for t in teams):
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, teams)
    return teams

@lru_cache(maxsize=4)
def college_events_by_date(sport, year):
    out = defaultdict(list)
    if sport == 'ncaaf':
        try:
            for g in cfbd_schedule(year):
                stamp = pd.to_datetime(g.get('startDate'), utc=True, errors='coerce')
                if pd.isna(stamp): continue
                cs = []
                for side in ('home','away'):
                    name, tid, score = (g.get(side+k) for k in ('Team','Id','Points'))
                    if not name or tid is None or number(score) is None: break
                    cs.append({'team':{'id':str(tid),'displayName':name,'location':name},'score':score,'homeAway':side,'recovery_stats':{}})
                if len(cs)==2:
                    out[stamp.strftime('%Y%m%d')].append({'id':'cfbd:'+str(g['id']), 'date':stamp.isoformat(), 'competitions':[{'status':{'type':{'completed':True}},'competitors':cs}], 'recovery_provider':'cfbd'})
        except Exception as exc:
            print(f'CFBD schedule {year}: {exc}', flush=True)
        return out
    dates = {}
    for gid, pair in college_index(sport, year).items():
        if len(pair) != 2: continue
        competitors = []
        for row in pair:
            if sport == 'ncaab':
                name = row.get('team_display_name') or row.get('team_name') or row.get('team_location')
                location = row.get('team_location') or name
                score = row.get('team_score', row.get('points'))
                tid = row.get('team_id')
                stats = dict(row)
                for target, keys in {'FGA':('field_goals_attempted',), 'FTA':('free_throws_attempted',), 'OREB':('offensive_rebounds',), 'TOV':('total_turnovers','turnovers'), 'fieldGoals':('field_goals_made_field_goals_attempted',), 'freeThrows':('free_throws_made_free_throws_attempted',)}.items():
                    for k in keys:
                        if row.get(k) is not None: stats[target] = row[k]; break
                for canonical, direct, pair in (("fieldGoalsMade-fieldGoalsAttempted", "FGA", "fieldGoals"), ("freeThrowsMade-freeThrowsAttempted", "FTA", "freeThrows")):
                    if stats.get(pair) is not None: stats[canonical] = stats[pair]
                    elif number(stats.get(direct)) is not None: stats[canonical] = "0-" + str(stats[direct])
                if stats.get("OREB") is not None: stats["offensiveRebounds"] = stats["OREB"]
                if stats.get("TOV") is not None: stats["totalTurnovers"] = stats["TOV"]
                stamp = row.get('game_date') or row.get('game_date_time')
                home = row.get('team_home_away')
            else:
                name = location = row.get('school')
                score = row.get('points')
                tid = row.get('teamId', row.get('team_id')) or name
                stats = {s.get('category'):s.get('stat') for s in row.get('stats', [])}
                if 'totalYards' in stats and 'yardsPerPlay' in stats:
                    pass  # existing metrics handles these categories
                stamp = dates.get(gid)
                home = row.get('homeAway', row.get('home_away'))
            if not name or tid is None or number(score) is None: break
            competitors.append({'team':{'id':str(tid),'displayName':name,'location':location},'score':score,'homeAway':home,'recovery_stats':stats})
        if len(competitors)!=2: continue
        date = pd.to_datetime(stamp, utc=True, errors='coerce')
        if pd.isna(date): continue
        eid = gid if sport == 'ncaab' else 'cfbd:'+gid
        out[date.strftime('%Y%m%d')].append({'id':eid,'date':date.isoformat(),'competitions':[{'status':{'type':{'completed':True}},'competitors':competitors}], 'recovery_provider': 'sportsdataverse' if sport=='ncaab' else 'cfbd'})
    return out


def verified_basketball_totals(summary, competitors, scores):
    """Recover explicitly published team totals in player boxscore groups."""
    import re
    result = {}
    expected = {str(c['team']['id']): score for c, score in zip(competitors, scores)}
    for team in summary.get('boxscore', {}).get('players', []):
        tid = str(team.get('team', {}).get('id'))
        if tid not in expected:
            continue
        candidates = []
        for group in team.get('statistics', []):
            labels = group.get('labels') or group.get('names') or []
            totals = group.get('totals') or []
            if len(labels) != len(totals) or len(set(labels)) != len(labels):
                continue
            d = dict(zip(labels, totals))
            if number(d.get('PTS')) != expected[tid]:
                continue
            def pair(key):
                m = re.fullmatch(r'(\d+)\s*[-/]\s*(\d+)', str(d.get(key, '')))
                return tuple(map(int, m.groups())) if m else None
            fg, ft, three = pair('FG'), pair('FT'), pair('3PT')
            if not all((fg, ft, three)) or any(a>b for a,b in (fg,ft,three)):
                continue
            if three[0] > fg[0] or three[1] > fg[1] or 2*fg[0]+three[0]+ft[0] != expected[tid]:
                continue
            orb, tov = number(d.get('OREB')), number(d.get('TO'))
            if orb is None or tov is None or min(orb,tov)<0 or fg[1]<=0:
                continue
            candidates.append({'FGA':fg[1], 'FTA':ft[1], 'OREB':orb, 'TO':tov})
        if candidates and all(c == candidates[0] for c in candidates):
            result[tid] = candidates[0]
    return result


def collect_game(
    sport,
    event,
    competitors,
    names,
    scores,
):

    if event.get("recovery_provider") == "cfbd":
        boxes = {}
        for row in cfbd_box(event['id'].split(':',1)[1]):
            tid = str(row.get('teamId', row.get('team_id')))
            for c, score in zip(competitors, scores):
                if (tid == str(c['team']['id']) or (tid == 'None' and clean(row.get('school')) == clean(c['team'].get('location')))) and number(row.get('points')) == score:
                    tid = str(c['team']['id'])
                    boxes[tid] = {v['category']:v.get('stat') for v in row.get('stats',[]) if v.get('category')}
                    b = boxes[tid]
                    if b.get("rushingAttempts") is None and b.get("rushingAtt") is not None: b["rushingAttempts"] = b["rushingAtt"]
                    if b.get("completionAttempts") is None and b.get("passingAttempts") is not None and b.get("passingCompletions") is not None:
                        b["completionAttempts"] = str(b["passingCompletions"]) + "-" + str(b["passingAttempts"])
    elif event.get("recovery_provider"):
        boxes = {str(c["team"]["id"]): c["recovery_stats"] for c in competitors}
    else:
        summary = {} if str(event["id"]).startswith("cfbd:") else get(LEAGUES[sport], "summary", event=event["id"])
        boxes = extract_boxes(summary)
        if sport == 'ncaab' and str(summary.get('header', {}).get('id')) == str(event['id']):
            for tid, totals in verified_basketball_totals(summary, competitors, scores).items():
                if None in metrics(sport, boxes.get(tid, {}), scores[[str(c['team']['id']) for c in competitors].index(tid)]):
                    boxes[tid] = {**totals, **{k:v for k,v in boxes.get(tid, {}).items() if v is not None}}
    # CFBD can expose a box score for an ESPN game ID even when the
    # season schedule omits the game. Verify both school names and scores.
    if sport == "ncaaf" and not event.get("recovery_provider") and str(event["id"]).isdigit() and any(None in metrics(sport, boxes.get(str(c["team"]["id"]), {}), score) for c, score in zip(competitors, scores)):
        try:
            candidates = cfbd_box(event["id"])
            aligned = []
            for name, score in zip(names, scores):
                matches = [r for r in candidates if clean(r.get("school")) == clean(name) and number(r.get("points")) == score]
                if len(matches) != 1: break
                aligned.append(matches[0])
            if len(aligned) == 2 and aligned[0] is not aligned[1]:
                for c, score, row in zip(competitors, scores, aligned):
                    tid = str(c["team"]["id"])
                    raw = {v["category"]:v.get("stat") for v in row.get("stats", []) if v.get("category")}
                    if raw.get("rushingAtt") is not None: raw.setdefault("rushingAttempts", raw["rushingAtt"])
                    if raw.get("passingAttempts") is not None and raw.get("passingCompletions") is not None:
                        raw.setdefault("completionAttempts", str(raw["passingCompletions"])+"-"+str(raw["passingAttempts"]))
                    if None not in metrics(sport, raw, score):
                        boxes[tid] = raw
        except (requests.RequestException, ValueError) as exc:
            print(f"CFBD direct box {event['id']}: {exc}", flush=True)

    backup = ROOT / "automation_data" / "verified_boxscore_backups" / sport / (str(event["id"]) + ".json")
    if backup.exists():
        extra = read_json(backup, {})
        header = extra.get("header", {})
        if str(header.get("id")) == str(event["id"]):
            for tid, stats in extract_boxes(extra).items():
                boxes[tid] = {**stats, **boxes.get(tid, {})}

    values = [
        metrics(
            sport,
            boxes.get(
                str(c["team"]["id"]),
                {},
            ),
            score,
        )
        for c, score in zip(
            competitors,
            scores,
        )
    ]

    # Provider rows use TOV; collector expects TO or turnovers.
    if sport == "ncaab" and event.get("recovery_provider"):
        for stats in boxes.values():
            if stats.get("TOV") is not None:
                stats["totalTurnovers"] = stats["TOV"]
        values = [metrics(sport, boxes.get(str(c["team"]["id"]), {}), score) for c, score in zip(competitors, scores)]

    official_id = None
    if sport == "nba" and any(None in pair for pair in values):
        try:
            recovered = nba_official_values(event, competitors, scores, names)
            if recovered:
                official_id, fallback = recovered
                values = [tuple(a if a is not None else b for a,b in zip(old,new)) for old,new in zip(values,fallback)]
        except Exception as exc:
            print(f"NBA alternative unavailable for {event['id']}: {exc}", flush=True)

    # IMPORTANT FIX:
    # Missing efficiency no longer discards
    # a verified historical game.

    rows = []

    for i in range(2):

        rows.append({

            "Team": names[i],

            "offensive_efficiency":
                values[i][0],

            "defensive_efficiency":
                values[1 - i][0],

            "pace":
                values[i][1],

            "team_rating":
                scores[i] - scores[1 - i],

        })

    game = {

        "id": str(event["id"]),

        "date": event["date"],

        "scores": scores,

        "team_ids": [
            str(c["team"]["id"])
            for c in competitors
        ],

        "rows": rows,

        "verified_match": True,

    }

    if event.get("recovery_provider"):
        game["recovery_provider"] = event["recovery_provider"]
    if official_id is not None:
        game["nba_official_game_id"] = official_id

    game["efficiency_complete"] = (
        efficiency_complete(game)
    )

    game["statistics_complete"] = (
        statistics_complete(game)
    )

    game["missing_fields"] = {

        row["Team"]: [
            key
            for key in METRIC_FIELDS
            if row.get(key) is None
        ]

        for row in rows

    }

    game["available_boxscore_keys"] = {

        team_id: sorted(stats.keys())

        for team_id, stats in boxes.items()

    }

    return game


# ============================================================
# PRESERVE EXISTING STATISTICS
# ============================================================

def merge_game(old, new):

    if not old:
        return new

    old_rows = {
        row["Team"]: row
        for row in old.get("rows", [])
    }

    for row in new.get("rows", []):

        previous = old_rows.get(
            row["Team"], {}
        )

        for key in METRIC_FIELDS:

            if (
                previous.get(key) is not None
            ):

                row[key] = previous[key]

    if all(row.get(k) == old_rows.get(row["Team"], {}).get(k) for row in new.get("rows", []) for k in METRIC_FIELDS):
        return old
    new["efficiency_complete"] = (
        efficiency_complete(new)
    )

    new["statistics_complete"] = (
        statistics_complete(new)
    )

    new["missing_fields"] = {

        row["Team"]: [
            key
            for key in METRIC_FIELDS
            if row.get(key) is None
        ]

        for row in new.get("rows", [])

    }

    return new


# ============================================================
# EXISTING HISTORICAL MATCHES
# ============================================================

def existing_signature(game, expected):

    rows = game.get("rows", [])

    if len(rows) != 2:
        return None

    names = (
        rows[0].get("Team"),
        rows[1].get("Team"),
    )

    scores = game.get("scores")

    if isinstance(scores, list) and len(scores) == 2:

        direct = (
            names[0],
            names[1],
            scores[0],
            scores[1],
        )

        reverse = (
            names[1],
            names[0],
            scores[1],
            scores[0],
        )

        if direct in expected:
            return direct

        if reverse in expected:
            return reverse

        return None

    # Compatibility with older cache files
    # that did not store final scores.

    margin = number(
        rows[0].get("team_rating")
    )

    candidates = []

    for item in expected:

        if (
            item[:2] == names
            and item[2] - item[3] == margin
        ):

            candidates.append(item)

        elif (
            item[:2] == names[::-1]
            and item[3] - item[2] == margin
        ):

            candidates.append(item)

    if len(candidates) == 1:
        return candidates[0]

    return None


# ============================================================
# HISTORICAL SNAPSHOTS
# ============================================================

def snapshots(games, dates, sport):

    by_team = defaultdict(list)

    for game in games:

        date = pd.to_datetime(
            game.get("date"),
            utc=True,
            errors="coerce",
        )

        if pd.isna(date):
            continue

        for row in game_rows(sport, game.get("rows", [])):

            if row.get("Team"):

                by_team[row["Team"]].append(
                    (date, row)
                )

    output = []

    for team, entries in by_team.items():

        entries.sort(key=lambda x: x[0])

        index = 0

        recent = []

        for day in dates:

            stamp = day - pd.Timedelta(days=1)

            # Preserve conservative historical
            # availability restrictions.

            while (
                index < len(entries)
                and entries[index][0].normalize()
                < stamp - pd.Timedelta(days=1)
            ):

                recent.append(entries[index])

                index += 1

            cutoff = (
                stamp
                - pd.Timedelta(
                    days=WINDOWS[sport] + 1
                )
            )

            recent = [
                item
                for item in recent
                if item[0] >= cutoff
            ]

            if not recent:
                continue

            record = {

                "Team": team,

                "available_at": stamp.isoformat(),

                **dict.fromkeys(FIELDS),

            }

            # Calculate each field independently.
            # Missing efficiency does not remove
            # verified team-rating information.

            for key in METRIC_FIELDS:

                values = [

                    number(item[1].get(key))

                    for item in recent[-10:]

                ]

                values = [
                    value
                    for value in values
                    if value is not None
                ]

                if values:

                    record[key] = (
                        sum(values) / len(values)
                    )

            output.append(record)

    return pd.DataFrame(

        output,

        columns=[
            "Team",
            "available_at",
        ] + FIELDS,

    )


# ============================================================
# MAIN HISTORICAL COLLECTION
# ============================================================

def run(
    sport,
    limit,
    repair_partial=False,
    repair_stats=False,
    start_date=None,
):

    print(
        f"\nStarting {sport.upper()}",
        flush=True,
    )

    history = pd.read_csv(

        ROOT / f"{sport}_betting_data.csv",

        usecols=[
            "date",
            "home_team",
            "away_team",
            "home_score",
            "away_score",
        ],

    )

    history["date"] = pd.to_datetime(

        history["date"],

        utc=True,

        errors="coerce",

    ).dt.normalize()

    for key in ("home_score", "away_score"):

        history[key] = pd.to_numeric(
            history[key],
            errors="coerce",
        )

    history = history.dropna()

    history = history[
        history.date
        < pd.Timestamp.now(tz="UTC").normalize()
    ]

    history = history.drop_duplicates()

    teams, ids = load_team_mapping(
        sport,
        history,
    )

    grouped = {
        day: group
        for day, group in history.groupby("date")
    }

    dates = sorted(grouped)

    expected_by_day = {}

    for day, group in grouped.items():

        expected_by_day[day] = {

            (
                row.home_team,
                row.away_team,
                float(row.home_score),
                float(row.away_score),
            )

            for row in group.itertuples()

        }

    cache = (
        ROOT / "automation_data"
        / "historical_boxscores"
        / sport
    )

    cache.mkdir(
        parents=True,
        exist_ok=True,
    )

    pending = []

    for day in dates:

        stem = day.strftime("%Y%m%d")

        datafile = cache / f"{stem}.json"

        failure = cache / f"{stem}.failed"

        coverage = cache / f"{stem}.coverage"

        statfile = cache / f"{stem}.stats_missing"

        if not datafile.exists():

            pending.append(day)

        elif failure.exists():

            pending.append(day)

        elif repair_partial and (coverage.exists() or
            expected_by_day[day] - {existing_signature(g, expected_by_day[day])
                for g in read_json(datafile, [])}):

            pending.append(day)

        elif repair_stats:

            games = read_json(datafile, [])

            if (
                statfile.exists()
                or any(
                    not statistics_complete(game)
                    for game in games
                )
            ):

                pending.append(day)

    print(
        sport,
        "historical dates:", len(dates),
        "pending dates:", len(pending),
        flush=True,
    )

    event_owners = {}
    historical_team_ids = defaultdict(set)

    for path in sorted(cache.glob("*.json")):

        for game in read_json(path, []):

            if sport in SPORTS:
                for row, team_id in zip(game.get("rows", []), game.get("team_ids") or []):
                    if row.get("Team") and team_id:
                        historical_team_ids[row["Team"]].add(str(team_id))
            event_owners.setdefault(
                str(game["id"]),
                path.stem,
            )

    blocked = False

    if start_date is not None:
        pending = [day for day in pending if day.strftime("%Y-%m-%d") >= start_date]

    for day in pending[:limit]:

        stem = day.strftime("%Y%m%d")

        datafile = cache / f"{stem}.json"

        failure = cache / f"{stem}.failed"

        coverage = cache / f"{stem}.coverage"

        statfile = cache / f"{stem}.stats_missing"

        existing = read_json(datafile, [])

        games = {
            str(game["id"]): game
            for game in existing
        }

        expected = expected_by_day[day]

        matched = set()

        for game in games.values():

            signature = existing_signature(
                game,
                expected,
            )

            if signature is not None:
                matched.add(signature)

        initial_matched = set(matched)
        initial_complete = {existing_signature(g, expected) for g in games.values() if statistics_complete(g)}
        diagnostics = Counter()

        rejected = []

        seen = set()

        try:

            # Retry previously matched games with
            # missing statistics only when requested.

            if repair_stats:

                for event_id, old in list(games.items()):

                    if statistics_complete(old):
                        continue

                    signature = existing_signature(
                        old,
                        expected,
                    )

                    if signature is None:
                        continue

                    # Older cached games without team IDs
                    # are recovered through the scoreboard.

                    team_ids = old.get("team_ids")

                    scores = old.get("scores")

                    if (
                        not isinstance(team_ids, list)
                        or len(team_ids) != 2
                        or not isinstance(scores, list)
                        or len(scores) != 2
                    ):
                        continue

                    competitors = [
                        {"team": {"id": team_id}}
                        for team_id in team_ids
                    ]

                    names = [
                        row["Team"]
                        for row in old["rows"]
                    ]

                    if event_id.startswith("cfbd:"):
                        continue  # recover through verified CFBD schedule, not ESPN

                    event = {
                        "id": event_id,
                        "date": old["date"],
                    }

                    try:
                        updated = collect_game(
                            sport,
                            event,
                            competitors,
                            names,
                            scores,
                        )
                    except PermissionError:
                        raise
                    except (requests.RequestException, ValueError) as exc:
                        diagnostics["summary_request_failed"] += 1
                        print(f"{sport} event {event_id}: {exc}", flush=True)
                        continue

                    games[event_id] = merge_game(
                        old,
                        updated,
                    )
                    if updated.get("nba_official_game_id"):
                        diagnostics["nba_official_matches"] += 1

                    seen.add(event_id)

                    diagnostics["statistics_retried"] += 1

                    write_json(
                        datafile,
                        list(games.values()),
                    )

            # Recover exact-date college matches before repeating ESPN searches.
            if sport in ("ncaaf", "ncaab") and (expected - matched or any(not statistics_complete(g) for g in games.values())):
                year = day.year + int(day.month >= 8) if sport == "ncaab" else day.year - int(day.month <= 2)
                provider_events = college_events_by_date(sport, year)
                print(f"{sport} alternative {stem}: {len(provider_events.get(stem, []))} exact-date events", flush=True)
                diagnostics["college_alternative_events"] += len(provider_events.get(stem, []))
                candidates = [(day, event) for event in provider_events.get(stem, [])]
                for offset in (-1, 1):
                    other = day + pd.Timedelta(days=offset)
                    other_year = other.year + int(other.month >= 8) if sport == "ncaab" else other.year - int(other.month <= 2)
                    other_events = college_events_by_date(sport, other_year)
                    candidates.extend((other, event) for event in other_events.get(other.strftime('%Y%m%d'), []))
                exact_signatures = set()
                for candidate_day, candidate_event in candidates:
                    if candidate_day != day: continue
                    parsed_candidate = parse_event(candidate_event)
                    candidate_match = match_game(*parsed_candidate, expected, teams, {} if candidate_event.get("recovery_provider") == "cfbd" else ids, sport=sport) if parsed_candidate else None
                    if candidate_match: exact_signatures.add(candidate_match[3])
                for provider_day, event in candidates:
                    parsed = parse_event(event)
                    if not parsed: continue
                    result = match_game(*parsed, expected, teams, {} if event.get("recovery_provider") == "cfbd" else ids, sport=sport)
                    if not result: continue
                    cs, names, scores, signature = result
                    if signature in matched and any(existing_signature(g, expected) == signature and statistics_complete(g) for g in games.values()):
                        continue
                    if provider_day != day and (signature in exact_signatures or signature in expected_by_day.get(provider_day, set())):
                        diagnostics["ambiguous_adjacent_provider_date"] += 1
                        continue
                    if event_owners.get(str(event["id"])) not in (None, stem):
                        continue
                    existing_keys = [k for k,g in games.items() if existing_signature(g, expected) == signature]
                    if len(existing_keys)>1: continue
                    eid = existing_keys[0] if existing_keys else str(event["id"])
                    old = games.get(eid)
                    if old and statistics_complete(old): continue
                    if event_owners.get(eid) not in (None, stem): continue
                    try:
                        game = collect_game(sport, event, cs, names, scores)
                    except (requests.RequestException, ValueError) as exc:
                        diagnostics['college_alternative_request_failed'] += 1
                        print(f"{sport} alternative {event['id']}: {exc}", flush=True)
                        continue
                    if old:
                        # Preserve original identity and order; align recovered rows by team.
                        by_name = {r["Team"]: r for r in game["rows"]}
                        game["rows"] = [by_name[r["Team"]] for r in old["rows"]]
                        game["id"] = old["id"]
                        game["date"] = old["date"]
                        game["scores"] = old.get("scores", game["scores"])
                        game["team_ids"] = old.get("team_ids", game["team_ids"])
                    merged = merge_game(old, game)
                    if old and all(merged["rows"][i].get(k) == old["rows"][i].get(k) for i in range(2) for k in METRIC_FIELDS):
                        diagnostics["college_no_statistical_gain"] += 1
                        continue
                    games[eid] = merged
                    event_owners[str(event["id"])] = stem
                    event_owners[eid] = stem
                    matched.add(signature)
                    diagnostics["college_alternative_matches"] += 1
                    if statistics_complete(games[eid]):
                        diagnostics["college_alternative_complete"] += 1
                    write_json(datafile, list(games.values()))

            # Search the original date and adjacent dates.

            searches = [(0, False), (0, True), (-1, False), (1, False), (-1, True), (1, True)]
            if sport in SPORTS:
                searches = [(0, False), (0, "schedule"), (0, True), (-1, False), (1, False), (-1, "schedule"), (1, "schedule"), (-1, True), (1, True)]
            for offset, expanded in searches:

                if FOCUSED_REPAIR and expanded is True:
                    diagnostics["broad_search_skipped"] += 1
                    continue

                if expanded is True and sport not in ("ncaaf", "ncaab"):
                    continue

                missing = expected - matched

                incomplete = any(
                    not statistics_complete(game)
                    for game in games.values()
                )

                if not missing and (not repair_stats or not incomplete or all(g.get("team_ids") and g.get("scores") for g in games.values() if not statistics_complete(g))):
                    break

                search_day = (
                    day + pd.Timedelta(days=offset)
                ).strftime("%Y%m%d")

                if expanded == "schedule":
                    team_ids = set()
                    for h, a, _, _ in missing:
                        for name in (h, a):
                            candidates = historical_team_ids[name] | {k for k, v in ids.items() if v == name}
                            if len(candidates) == 1:
                                team_ids.update(candidates)
                    search_date = day + pd.Timedelta(days=offset)
                    season = (search_date.year - int(search_date.month <= 2) if sport in ("nfl", "ncaaf") else search_date.year + int(search_date.month >= 8) if sport in ("nba", "nhl", "ncaab") else search_date.year)
                    events_by_id = {}
                    for team_id in sorted(team_ids):
                        for event in college_team_schedule(team_id, season, sport):
                            stamp = pd.to_datetime(event.get("date"), utc=True, errors="coerce")
                            if pd.notna(stamp) and stamp.strftime("%Y%m%d") == search_day and event.get("id"):
                                events_by_id[str(event["id"])] = event
                    events = list(events_by_id.values())
                    print(f"{sport} team schedule {search_day}: {len(events)} events", flush=True)
                else:
                    if expanded is True and sport == "ncaaf":
                        events = college_scoreboard(search_day, True)
                    elif expanded is True and sport == "ncaab":
                        events = basketball_expanded(search_day)
                    else:
                        events = get_scoreboard(sport, search_day)
                diagnostics["scoreboard_events"] += len(events)

                for event in events:

                    parsed = parse_event(event)

                    if parsed is None:

                        diagnostics["skipped_events"] += 1

                        continue

                    event_id = str(event["id"])

                    if event_id in seen:
                        continue

                    owner = event_owners.get(event_id)

                    if owner and owner != stem:

                        diagnostics["already_cached"] += 1

                        continue

                    old = games.get(event_id)

                    if old and (
                        statistics_complete(old)
                        or not repair_stats
                    ):
                        continue

                    competitors, scores = parsed

                    result = match_game(

                        competitors,

                        scores,

                        expected,

                        teams,

                        ids,
                        sport=sport,

                    )

                    if result is None:

                        rejected.append({"event_id": event_id, "teams": [c["team"].get("displayName") for c in competitors], "scores": scores, "search_day": search_day})
                        diagnostics[
                            "unrelated_or_unmatched_event"
                        ] += 1

                        continue

                    (
                        competitors,
                        names,
                        scores,
                        signature,
                    ) = result

                    if signature in matched and not old:
                        continue

                    if offset != 0 and not old:

                        other_day = (
                            day
                            + pd.Timedelta(days=offset)
                        )

                        if signature in expected_by_day.get(
                            other_day, set()
                        ):

                            diagnostics[
                                "ambiguous_adjacent_date"
                            ] += 1

                            continue

                    seen.add(event_id)
                    try:
                        game = collect_game(
    
                            sport,
    
                            event,
    
                            competitors,
    
                            names,
    
                            scores,
    
                        )
                    except PermissionError:
                        raise
                    except (requests.RequestException, ValueError) as exc:
                        diagnostics["summary_request_failed"] += 1
                        print(f"{sport} event {event_id}: {exc}", flush=True)
                        continue

                    game = merge_game(old, game)

                    games[event_id] = game

                    event_owners[event_id] = stem

                    matched.add(signature)

                    if old:

                        diagnostics[
                            "statistics_retried"
                        ] += 1

                    else:

                        diagnostics[
                            "new_verified_games"
                        ] += 1

                    if not efficiency_complete(game):

                        diagnostics[
                            "missing_efficiency"
                        ] += 1

                    if not statistics_complete(game):

                        diagnostics[
                            "incomplete_statistics"
                        ] += 1

                    # Save immediately after each
                    # verified game to preserve progress.

                    write_json(
                        datafile,
                        list(games.values()),
                    )

            missing = expected - matched

            incomplete_games = [

                {

                    "event_id": event_id,

                    "teams": [
                        row.get("Team")
                        for row in game.get("rows", [])
                    ],

                    "missing_fields": {

                        row.get("Team"): [

                            key

                            for key in METRIC_FIELDS

                            if row.get(key) is None

                        ]

                        for row in game.get("rows", [])

                    },

                    "available_boxscore_keys":
                        game.get(
                            "available_boxscore_keys",
                            {},
                        ),

                }

                for event_id, game in games.items()

                if not statistics_complete(game)

            ]

            audit = {

                "sport": sport,

                "date": str(day.date()),

                "expected_games": len(expected),

                "matched_games": len(matched),

                "unmatched_games": sorted(missing),

                "cached_games": len(games),

                "complete_efficiency_games": sum(

                    efficiency_complete(game)

                    for game in games.values()

                ),

                "complete_statistics_games": sum(

                    statistics_complete(game)

                    for game in games.values()

                ),

                "incomplete_statistics_games":
                    len(incomplete_games),

                "diagnostics": dict(diagnostics),
                "rejected_events": rejected,

            }

            if games:

                write_json(
                    datafile,
                    list(games.values()),
                )

            if missing:

                write_json(coverage, audit)

            else:

                coverage.unlink(missing_ok=True)

            if incomplete_games:

                write_json(

                    statfile,

                    {

                        **audit,

                        "games": incomplete_games,

                    },

                )

            else:

                statfile.unlink(missing_ok=True)

            if not games and expected:

                raise ValueError(
                    "No verified historical games"
                )

            failure.unlink(missing_ok=True)

            print(

                sport,

                day.date(),

                "verified:", len(matched),

                "unmatched:", len(missing),

                "missing statistics:",
                    len(incomplete_games),

                "new games:",
                    len(matched - initial_matched),
                "newly complete:", len({existing_signature(g, expected) for g in games.values() if statistics_complete(g)} - initial_complete - {None}),

                flush=True,

            )

        except PermissionError as exc:

            if games:

                write_json(
                    datafile,
                    list(games.values()),
                )

            atomic(
                failure,
                str(exc).encode(),
            )

            print(
                sport,
                "Provider access stopped:",
                exc,
                flush=True,
            )

            blocked = True

            break

        except (

            requests.RequestException,

            ValueError,

            KeyError,

            IndexError,

            TypeError,

        ) as exc:

            if games:

                write_json(
                    datafile,
                    list(games.values()),
                )

            atomic(
                failure,
                str(exc).encode(),
            )

            write_json(

                coverage,

                {

                    "date": str(day.date()),

                    "expected_games": len(expected),

                    "matched_games": len(matched),

                    "unmatched_games": sorted(
                        expected - matched
                    ),

                    "diagnostics": dict(diagnostics),

                    "error": str(exc),

                },

            )

            print(

                sport,

                day.date(),

                "FAILED; progress preserved:",

                exc,

                flush=True,

            )

        time.sleep(0.25)

    # ========================================================
    # REBUILD HISTORICAL SNAPSHOTS
    # ========================================================

    all_games = {}
    unmatched_cache_records = 0
    duplicate_cache_records = 0
    matched_by_day = defaultdict(set)

    for path in sorted(cache.glob("*.json")):

        for game in read_json(path, []):

            event_id = str(game["id"])

            day = pd.to_datetime(path.stem, format="%Y%m%d", utc=True, errors="coerce")
            signature = existing_signature(game, expected_by_day.get(day, set()))
            if signature is None:
                unmatched_cache_records += 1
                continue
            if event_id in all_games or signature in matched_by_day[day]:
                duplicate_cache_records += 1
                continue
            matched_by_day[day].add(signature)
            all_games[event_id] = game

    frame = snapshots(

        list(all_games.values()),

        dates,

        sport,

    )

    output = (
        ROOT
        / f"{sport}_provider_stats_reconstructed.csv"
    )

    if not frame.empty:

        atomic(
            output,
            frame.to_csv(index=False).encode(),
        )

    remaining = sum(

        not (
            cache / f"{day:%Y%m%d}.json"
        ).exists()

        for day in dates

    )

    partial = sum(

        (
            cache / f"{day:%Y%m%d}.coverage"
        ).exists()

        for day in dates

    )

    failed = sum(

        (
            cache / f"{day:%Y%m%d}.failed"
        ).exists()

        for day in dates

    )

    complete_efficiency = sum(

        efficiency_complete(game)

        for game in all_games.values()

    )

    complete_statistics = sum(

        statistics_complete(game)

        for game in all_games.values()

    )

    report = {

        "sport": sport,

        "cached_games": len(all_games),
        "expected_games": sum(map(len, expected_by_day.values())),
        "unmatched_expected_games": sum(len(expected_by_day[d] - matched_by_day[d]) for d in dates),
        "excluded_unmatched_cache_records": unmatched_cache_records,
        "excluded_duplicate_cache_records": duplicate_cache_records,

        "snapshots": len(frame),

        "remaining_dates": remaining,

        "coverage_warning_dates": partial,

        "failed_dates": failed,

        "complete_efficiency_games":
            complete_efficiency,

        "complete_statistics_games":
            complete_statistics,

        "incomplete_statistics_games":
            len(all_games) - complete_statistics,

        "efficiency_coverage_pct": (

            round(
                100 * complete_efficiency
                / len(all_games),
                2,
            )

            if all_games else 0

        ),

        "statistics_coverage_pct": (

            round(
                100 * complete_statistics
                / len(all_games),
                2,
            )

            if all_games else 0

        ),

        "snapshot_field_coverage": {

            key: int(frame[key].notna().sum())

            for key in FIELDS

        },

        "all_expected_core_coverage_pct": round(100 * complete_statistics / max(1, sum(map(len, expected_by_day.values()))), 4),
        "snapshot_duplicate_keys": int(frame.duplicated(["Team", "available_at"]).sum()),
        "unresolved_games": [{"date": str(d.date()), "games": sorted(expected_by_day[d] - matched_by_day[d])} for d in dates if expected_by_day[d] - matched_by_day[d]],
        "repair_partial": repair_partial,

        "repair_stats": repair_stats,

        "provider_blocked": blocked,

    }

    write_json(

        ROOT / "automation_data"
        / f"{sport}_historical_coverage_report.json",

        report,

    )

    print(
        json.dumps(report, indent=2),
        flush=True,
    )

    get_scoreboard.cache_clear()
    college_scoreboard.cache_clear()
    college_team_schedule.cache_clear()
    basketball_expanded.cache_clear()

    return blocked


# ============================================================
# COMMAND LINE
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "sports",

        nargs="*",

        default=SPORTS,

    )

    parser.add_argument(

        "--days",

        type=int,

        default=10,

    )

    parser.add_argument(

        "--repair-partial",

        action="store_true",

    )

    parser.add_argument(

        "--repair-stats",

        action="store_true",

    )

    parser.add_argument("--start-date", type=lambda x: pd.Timestamp(x).strftime("%Y-%m-%d"))
    parser.add_argument("--comprehensive", action="store_true")
    parser.add_argument("--targeted", action="store_true", help="Retry unresolved games and incomplete statistics for NCAAF, NCAAB and NBA")
    parser.add_argument("--remaining-college", action="store_true", help="Repair only NCAAF and NCAAB")
    parser.add_argument("--probe", action="store_true", help="Limit targeted recovery to two pending dates per sport")
    parser.add_argument("--focused-repair", action="store_true", help="Skip repeated broad conference searches")
    parser.add_argument("--refresh-incomplete", action="store_true", help="Refresh alternative box-score caches")
    args = parser.parse_args()
    FOCUSED_REPAIR = args.focused_repair
    REFRESH_INCOMPLETE = args.refresh_incomplete
    if args.targeted or args.remaining_college:
        import os
        if not (os.getenv("CFBD_API_KEY") or os.getenv("COLLEGE_FOOTBALL_DATA_API_KEY")):
            print("WARNING: CFBD key missing locally; college football fallback will be unavailable.", flush=True)
        args.sports = ["ncaaf", "ncaab"] if args.remaining_college else ["ncaaf", "ncaab", "nba"]
        args.comprehensive = True
    if args.comprehensive:
        if not args.targeted or args.days == 10:
            args.days = 100000
        args.repair_partial = args.repair_stats = True

    if args.probe:
        args.days = 2
        args.repair_partial = args.repair_stats = True

    if args.days < 1:

        parser.error(
            "--days must be positive"
        )

    failures = {}
    completed_sports = []
    try:
        for sport in args.sports:
            try:
                blocked = run(sport, args.days, repair_partial=args.repair_partial,
                              repair_stats=args.repair_stats, start_date=args.start_date)
                if blocked:
                    failures[sport] = "Provider access stopped; resume later"
                    continue
                completed_sports.append(sport)
            except Exception as exc:
                failures[sport] = repr(exc)
                print(f"{sport}: {exc}", flush=True)
    except KeyboardInterrupt:
        failures["interrupted"] = "Run interrupted; reports for unfinished sports may be stale"
    finally:
        if args.comprehensive:
            target = ROOT / ("phase4_probe_report.zip" if args.probe else "phase4_remaining_report.zip" if (args.targeted or args.remaining_college) else "phase4_comprehensive_report.zip")
            with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("run_status.json", json.dumps({"sports": args.sports, "completed_sports": completed_sports, "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(), "errors": failures}, indent=2))
                for sport in SPORTS:
                    report = ROOT / "automation_data" / f"{sport}_historical_coverage_report.json"
                    if report.exists():
                        archive.write(report, report.relative_to(ROOT))
                    folder = ROOT / "automation_data" / "historical_boxscores" / sport
                    for path in folder.iterdir() if folder.exists() else []:
                        if path.suffix in (".coverage", ".failed", ".stats_missing"):
                            archive.write(path, path.relative_to(ROOT))
            print(f"Report: {target}", flush=True)
    if failures:
        raise SystemExit(1)

