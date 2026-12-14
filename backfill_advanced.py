"""Resumable historical ESPN boxscore reconstruction.

Preserves existing historical caches and live snapshots.
Supports NFL, NHL, NCAAF, NCAAB and NBA.
"""

import argparse
import json
import time
import random
import requests

from pathlib import Path
from collections import defaultdict, Counter
from functools import lru_cache

import pandas as pd

from update_advanced import (
    LEAGUES,
    FIELDS,
    WINDOWS,
    clean,
    match,
    metrics,
    number,
    get as provider_get,
)

from update_data import atomic


ROOT = Path(__file__).resolve().parent

SPORTS = [
    "nfl",
    "nhl",
    "ncaaf",
    "ncaab",
    "nba",
]


# ============================================================
# API RETRY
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

            response = getattr(
                exc,
                "response",
                None,
            )

            status = (
                response.status_code
                if response is not None
                else None
            )

            if status is not None and status not in (
                408,
                429,
                500,
                502,
                503,
                504,
            ):
                raise

            if attempt == 5:
                raise

            delay = (
                min(60, 2 ** (attempt + 1))
                + random.random()
            )

            if response is not None:

                try:
                    delay = max(
                        delay,
                        float(
                            response.headers.get(
                                "Retry-After",
                                0,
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

    return json.loads(
        path.read_text()
    )


def write_json(path, data):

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

    names = (
        set(history.home_team)
        | set(history.away_team)
    )

    groups = defaultdict(set)

    for name in names:
        groups[clean(name)].add(name)

    # Do not automatically resolve ambiguous names.

    teams = {
        key: next(iter(values))
        for key, values in groups.items()
        if len(values) == 1
    }

    valid = set(names)

    idpath = (
        ROOT
        / "automation_data"
        / f"{sport}_team_ids.json"
    )

    ids = read_json(idpath, {})

    ids = {
        str(key): value
        for key, value in ids.items()
        if value in valid
    }

    aliaspath = ROOT / "team_aliases.json"

    aliases = read_json(
        aliaspath,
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

    team_id = str(
        team.get("id", "")
    )

    mapped_name = match(
        team,
        teams,
    )

    saved_name = ids.get(team_id)

    # Conflicting identities require verification.

    if (
        saved_name
        and mapped_name
        and saved_name != mapped_name
    ):
        return None

    return mapped_name or saved_name


# ============================================================
# SCOREBOARD COLLECTION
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

    board = get(
        LEAGUES[sport],
        "scoreboard",
        **params,
    )

    if (
        not isinstance(board, dict)
        or not isinstance(
            board.get("events"),
            list,
        )
    ):
        raise ValueError(
            "Invalid ESPN scoreboard"
        )

    return board["events"]


# ============================================================
# EVENT VALIDATION
# ============================================================

def parse_event(event):

    if not isinstance(event, dict):
        return None, "malformed_event"

    competitions = event.get(
        "competitions"
    )

    if (
        not isinstance(competitions, list)
        or not competitions
        or not isinstance(
            competitions[0],
            dict,
        )
    ):
        return None, "missing_competitions"

    competition = competitions[0]

    competitors = competition.get(
        "competitors"
    )

    if (
        not isinstance(competitors, list)
        or len(competitors) != 2
    ):
        return None, "invalid_competitors"

    for competitor in competitors:

        if not isinstance(competitor, dict):
            return None, "invalid_competitor"

        team = competitor.get("team")

        if (
            not isinstance(team, dict)
            or not team.get("id")
        ):
            return None, "missing_team_id"

    status = (
        competition.get("status")
        or event.get("status")
        or {}
    )

    if not (
        status.get("type") or {}
    ).get("completed"):
        return None, "not_completed"

    if (
        not event.get("id")
        or not event.get("date")
    ):
        return None, "missing_event_information"

    competitors = sorted(
        competitors,
        key=lambda x: (
            x.get("homeAway") != "home"
        ),
    )

    scores = [
        number(c.get("score"))
        for c in competitors
    ]

    if None in scores:
        return None, "missing_scores"

    return (
        competitors,
        scores,
    ), None


# ============================================================
# HISTORICAL GAME MATCHING
# ============================================================

def match_game(
    competitors,
    scores,
    expected,
    teams,
    ids,
):

    names = [
        resolve_team(
            c["team"],
            teams,
            ids,
        )
        for c in competitors
    ]

    if None in names:
        return None, "unmatched_team_name"

    if names[0] == names[1]:
        return None, "ambiguous_team_identity"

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

        return (
            competitors,
            names,
            scores,
            direct,
        ), None

    if reverse in expected:

        return (
            list(reversed(competitors)),
            list(reversed(names)),
            list(reversed(scores)),
            reverse,
        ), None

    # Never accept a game solely because
    # the final scores happen to match.

    return None, "team_or_score_mismatch"


# ============================================================
# BOXSCORE EXTRACTION
# ============================================================

def extract_boxes(summary):

    boxes = {}

    boxscore = summary.get(
        "boxscore"
    ) or {}

    for box in boxscore.get(
        "teams",
        [],
    ):

        team = box.get("team") or {}

        team_id = team.get("id")

        if team_id is None:
            continue

        statistics = {}

        for stat in box.get(
            "statistics",
            [],
        ):

            if not isinstance(stat, dict):
                continue

            value = stat.get(
                "displayValue",
                stat.get("value"),
            )

            for key in (
                stat.get("name"),
                stat.get("abbreviation"),
                stat.get("label"),
            ):

                if key:
                    statistics[key] = value

        boxes[str(team_id)] = statistics

    return boxes


def collect_game(
    sport,
    event,
    competitors,
    names,
    scores,
):

    summary = get(
        LEAGUES[sport],
        "summary",
        event=event["id"],
    )

    boxes = extract_boxes(summary)

    if not boxes:
        return None, "missing_boxscore"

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

    if any(
        value[0] is None
        for value in values
    ):
        return None, "missing_efficiency_statistics"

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

    return {

        "id": str(event["id"]),

        "date": event["date"],

        "scores": scores,

        "rows": rows,

    }, None


# ============================================================
# HISTORICAL SNAPSHOTS
# ============================================================

def snapshots(games, dates, sport):

    by_team = defaultdict(list)

    for game in games:

        game_date = pd.to_datetime(
            game["date"],
            utc=True,
            errors="coerce",
        )

        if pd.isna(game_date):
            continue

        for row in game["rows"]:

            if not row.get("Team"):
                continue

            by_team[row["Team"]].append(
                (game_date, row)
            )

    output = []

    for team, entries in by_team.items():

        entries.sort(
            key=lambda x: x[0]
        )

        index = 0

        recent = []

        for day in dates:

            stamp = (
                day
                - pd.Timedelta(days=1)
            )

            # Preserve the original conservative
            # historical availability restriction.

            while (
                index < len(entries)
                and entries[index][0].normalize()
                < stamp - pd.Timedelta(days=1)
            ):

                recent.append(
                    entries[index]
                )

                index += 1

            cutoff = (
                stamp
                - pd.Timedelta(
                    days=WINDOWS[sport] + 1
                )
            )

            recent = [
                entry
                for entry in recent
                if entry[0] >= cutoff
            ]

            if not recent:
                continue

            record = {

                "Team": team,

                "available_at":
                    stamp.isoformat(),

                **dict.fromkeys(FIELDS),

            }

            for key in (

                "offensive_efficiency",

                "defensive_efficiency",

                "pace",

                "team_rating",

            ):

                values = [
                    entry[1].get(key)
                    for entry in recent[-10:]
                    if entry[1].get(key)
                    is not None
                ]

                if values:

                    record[key] = (
                        sum(values)
                        / len(values)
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
# RECOVER EXISTING CACHED MATCHES
# ============================================================

def existing_matches(games, expected):

    matched = set()

    for game in games:

        rows = game.get("rows", [])

        if len(rows) != 2:
            continue

        names = (
            rows[0].get("Team"),
            rows[1].get("Team"),
        )

        scores = game.get("scores")

        if (
            isinstance(scores, list)
            and len(scores) == 2
        ):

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
                matched.add(direct)

            elif reverse in expected:
                matched.add(reverse)

        else:

            # Older cache files did not store scores.
            # Only recognize an unambiguous pair
            # with a matching scoring margin.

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
                matched.add(candidates[0])

    return matched


# ============================================================
# MAIN HISTORICAL COLLECTION
# ============================================================

def run(
    sport,
    limit,
    repair_partial=False,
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

    for key in (
        "home_score",
        "away_score",
    ):

        history[key] = pd.to_numeric(

            history[key],

            errors="coerce",

        )

    history = history.dropna()

    history = history[

        history.date

        < pd.Timestamp.now(
            tz="UTC"
        ).normalize()

    ]

    history = history.drop_duplicates()

    teams, ids = load_team_mapping(
        sport,
        history,
    )

    grouped = {

        day: group

        for day, group
        in history.groupby("date")

    }

    dates = sorted(grouped)

    cache = (

        ROOT

        / "automation_data"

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

        if not datafile.exists():

            pending.append(day)

        elif failure.exists():

            pending.append(day)

        elif (
            repair_partial
            and coverage.exists()
        ):

            pending.append(day)

    print(

        sport,

        "historical dates:", len(dates),

        "pending or repair dates:", len(pending),

        flush=True,

    )

    # Prevent one ESPN event from being assigned
    # to multiple historical dates.

    event_owners = {}

    for path in sorted(cache.glob("*.json")):

        for game in read_json(path, []):

            event_owners.setdefault(

                str(game["id"]),

                path.stem,

            )

    for day in pending[:limit]:

        stem = day.strftime("%Y%m%d")

        datafile = cache / f"{stem}.json"

        failure = cache / f"{stem}.failed"

        coverage = cache / f"{stem}.coverage"

        existing = read_json(
            datafile,
            [],
        )

        rows = list(existing)

        existing_ids = {

            str(game["id"])

            for game in rows

        }

        expected = {

            (

                row.home_team,

                row.away_team,

                float(row.home_score),

                float(row.away_score),

            )

            for row in grouped[day].itertuples()

        }

        matched = existing_matches(

            rows,

            expected,

        )

        diagnostics = Counter()

        rejected = []

        seen_events = set()

        try:

            # First check the expected date.
            # Only search adjacent dates if needed.

            for offset in (0, -1, 1):

                missing = expected - matched

                if not missing:
                    break

                search_day = (

                    day

                    + pd.Timedelta(days=offset)

                ).strftime("%Y%m%d")

                events = get_scoreboard(

                    sport,

                    search_day,

                )

                for event in events:

                    if not isinstance(event, dict):

                        diagnostics[
                            "malformed_event"
                        ] += 1

                        continue

                    event_id = str(

                        event.get("id", "")

                    )

                    if event_id in seen_events:
                        continue

                    if event_id:
                        seen_events.add(event_id)

                    if event_id in existing_ids:
                        continue

                    owner = event_owners.get(
                        event_id
                    )

                    if owner and owner != stem:

                        diagnostics[
                            "event_already_cached"
                        ] += 1

                        continue

                    parsed, reason = parse_event(
                        event
                    )

                    if parsed is None:

                        diagnostics[reason] += 1

                        continue

                    competitors, scores = parsed

                    result, reason = match_game(

                        competitors,

                        scores,

                        expected - matched,

                        teams,

                        ids,

                    )

                    if result is None:

                        diagnostics[reason] += 1

                        rejected.append({

                            "event_id": event_id,

                            "date": event.get("date"),

                            "reason": reason,

                            "teams": [

                                c["team"].get(
                                    "displayName"
                                )

                                for c in competitors

                            ],

                            "team_ids": [

                                str(c["team"]["id"])

                                for c in competitors

                            ],

                            "scores": scores,

                        })

                        continue

                    (

                        competitors,

                        names,

                        scores,

                        signature,

                    ) = result

                    # Adjacent-date recovery must
                    # not steal a game belonging to
                    # another historical date.

                    if offset != 0:

                        other_day = (

                            day

                            + pd.Timedelta(days=offset)

                        )

                        other_group = grouped.get(
                            other_day
                        )

                        if other_group is not None:

                            other_expected = {

                                (

                                    r.home_team,

                                    r.away_team,

                                    float(r.home_score),

                                    float(r.away_score),

                                )

                                for r in
                                other_group.itertuples()

                            }

                            if signature in other_expected:

                                diagnostics[
                                    "ambiguous_adjacent_date"
                                ] += 1

                                continue

                    game, reason = collect_game(

                        sport,

                        event,

                        competitors,

                        names,

                        scores,

                    )

                    if game is None:

                        diagnostics[reason] += 1

                        rejected.append({

                            "event_id": event_id,

                            "reason": reason,

                            "teams": names,

                            "scores": scores,

                        })

                        continue

                    rows.append(game)

                    matched.add(signature)

                    existing_ids.add(event_id)

                    event_owners[event_id] = stem

                    diagnostics[
                        "recovered_games"
                    ] += 1

                    if offset != 0:

                        diagnostics[
                            "adjacent_date_recovery"
                        ] += 1

            # Preserve existing games and
            # prevent duplicate event IDs.

            rows = list({

                str(game["id"]): game

                for game in rows

            }.values())

            missing = expected - matched

            audit = {

                "sport": sport,

                "date": str(day.date()),

                "expected_games": len(expected),

                "matched_games": len(matched),

                "cached_games": len(rows),

                "new_games": len(rows) - len(existing),

                "unmatched_games": sorted(missing),

                "diagnostics": dict(diagnostics),

                "rejected_events": rejected,

            }

            if rows:

                write_json(
                    datafile,
                    rows,
                )

            if missing:

                write_json(
                    coverage,
                    audit,
                )

                print(

                    sport,

                    day.date(),

                    "coverage warning:",

                    len(missing),

                    "unmatched games;",

                    len(rows) - len(existing),

                    "new games recovered",

                    flush=True,

                )

            else:

                coverage.unlink(
                    missing_ok=True
                )

            if not rows and expected:

                raise ValueError(

                    "No verified matched boxscores; "
                    "date retained for recovery"

                )

            failure.unlink(
                missing_ok=True
            )

            print(

                sport,

                day.date(),

                len(rows),

                "cached boxscores",

                flush=True,

            )

        except PermissionError as exc:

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

            break

        except (

            requests.RequestException,

            ValueError,

            KeyError,

            IndexError,

            TypeError,

        ) as exc:

            # Preserve games recovered before
            # a temporary provider failure.

            if rows:

                rows = list({

                    str(game["id"]): game

                    for game in rows

                }.values())

                write_json(

                    datafile,

                    rows,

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

                    "rejected_events": rejected,

                    "error": str(exc),

                },

            )

            atomic(

                failure,

                str(exc).encode(),

            )

            print(

                sport,

                day.date(),

                "FAILED; retained for retry:",

                exc,

                flush=True,

            )

        time.sleep(0.25)

    # ========================================================
    # REBUILD HISTORICAL STATISTICAL SNAPSHOTS
    # ========================================================

    games = {}

    for path in sorted(cache.glob("*.json")):

        for game in read_json(path, []):

            games.setdefault(

                str(game["id"]),

                game,

            )

    frame = snapshots(

        list(games.values()),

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

            frame.to_csv(
                index=False
            ).encode(),

        )

    remaining = sum(

        not (

            cache

            / f"{day:%Y%m%d}.json"

        ).exists()

        for day in dates

    )

    partial = sum(

        (

            cache

            / f"{day:%Y%m%d}.coverage"

        ).exists()

        for day in dates

    )

    failed = sum(

        (

            cache

            / f"{day:%Y%m%d}.failed"

        ).exists()

        for day in dates

    )

    report = {

        "sport": sport,

        "cached_games": len(games),

        "snapshots": len(frame),

        "remaining_dates": remaining,

        "coverage_warning_dates": partial,

        "failed_dates": failed,

        "repair_partial": repair_partial,

    }

    write_json(

        ROOT

        / "automation_data"

        / f"{sport}_historical_coverage_report.json",

        report,

    )

    print(

        json.dumps(
            report,
            indent=2,
        ),

        flush=True,

    )

    get_scoreboard.cache_clear()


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

    args = parser.parse_args()

    if args.days < 1:

        parser.error(
            "--days must be positive"
        )

    for sport in args.sports:

        if sport not in SPORTS:

            parser.error(
                f"Unsupported sport: {sport}"
            )

        run(

            sport,

            args.days,

            repair_partial=args.repair_partial,

        )
