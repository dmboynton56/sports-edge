from datetime import date, datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

import pytest
import requests

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pga.live_leaderboard import (
    active_players_for_round_state,
    EspnScoreboardError,
    fetch_core_event,
    fetch_leaderboard_event,
    fetch_live_leaderboard,
    fetch_scoreboard,
    rounds_completed_from_leaderboard,
)
from src.pga import live_leaderboard as live_leaderboard_module
from src.pga.tournament_registry import (
    PgaRegistry,
    PgaTournament,
    event_status_for_phase,
    infer_phase,
    resolve_active_tournament,
)
from scripts import fetch_pga_field as fetch_pga_field_module
from scripts.fetch_pga_field import (
    DEFAULT_MIN_FIELD_PLAYERS,
    require_min_field_players,
)
from scripts.refresh_pga_tournament import (
    _field_fetch_command,
    _live_event_unmatched,
    _should_preserve_last_good_output,
    _should_skip_leaderboard,
    ensure_field,
    inactive_window_skip_message,
    main as refresh_pga_main,
    published_round_predictions_exist,
    validate_live_midtournament_or_raise,
)


def _tournament(key: str, priority: int = 0) -> PgaTournament:
    return PgaTournament(
        key=key,
        name="U.S. Open Championship",
        season=2026,
        course="Shinnecock Hills Golf Club",
        par=70,
        start_date=date(2026, 6, 18),
        end_date=date(2026, 6, 21),
        espn_match=("U.S. Open",),
        cut_size=2,
        cut_after_round=2,
        priority=priority,
    )


def test_field_fetch_command_dispatches_espn_source():
    tournament = PgaTournament(
        key="john_deere_classic_2026",
        name="John Deere Classic",
        season=2026,
        course="TPC Deere Run",
        par=71,
        start_date=date(2026, 7, 2),
        end_date=date(2026, 7, 5),
        espn_event_id="401811954",
        field_source="espn",
    )

    cmd = _field_fetch_command(tournament)

    assert cmd is not None
    assert "scripts/fetch_pga_field.py" in cmd
    assert "--event-id" in cmd
    assert "401811954" in cmd


def test_leaderboard_is_optional_outside_live_phase():
    assert _should_skip_leaderboard("pre", False) is True
    assert _should_skip_leaderboard("post", False) is True
    assert _should_skip_leaderboard("live", False) is False
    assert _should_skip_leaderboard("live", True) is True


def test_scoreboard_does_not_retry_non_retryable_espn_403(monkeypatch):
    response = requests.Response()
    response.status_code = 403
    error = requests.exceptions.HTTPError("403 Forbidden", response=response)
    calls = 0

    def fake_get(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise error

    monkeypatch.setattr(live_leaderboard_module.requests, "get", fake_get)

    with pytest.raises(EspnScoreboardError):
        fetch_scoreboard(max_attempts=3, backoff_seconds=0)

    assert calls == 1


def test_missing_pretournament_field_is_deferred(monkeypatch):
    tournament = _tournament("field_deferred")
    monkeypatch.setattr("scripts.refresh_pga_tournament._field_fetch_command", lambda _: ["fetch-field"])

    def fail_fetch(*args, **kwargs):
        raise subprocess.CalledProcessError(1, ["fetch-field"])

    monkeypatch.setattr("scripts.refresh_pga_tournament._run", fail_fetch)

    assert ensure_field(
        tournament,
        force=False,
        skip_fetch=False,
        dry_run=False,
        allow_unavailable=True,
    ) is False


def test_live_event_unmatched_detects_registry_drift():
    registry = PgaRegistry(season=2026, tournaments=(_tournament("us_open_2026"),))
    scoreboard = {
        "events": [
            {
                "name": "John Deere Classic",
                "competitions": [
                    {"status": {"type": {"state": "in", "completed": False}}, "competitors": []}
                ],
            }
        ]
    }

    assert _live_event_unmatched(registry, scoreboard) == "John Deere Classic"


def _qschool_scoreboard() -> dict:
    return {
        "events": [
            {
                "name": "PGA Tour Q-School presented by Korn Ferry",
                "competitions": [
                    {"status": {"type": {"state": "in", "completed": False}}, "competitors": []}
                ],
            }
        ]
    }


def test_unregistered_espn_event_is_clean_skip():
    registry = PgaRegistry(season=2026, tournaments=(_tournament("us_open_2026"),))
    message = inactive_window_skip_message(
        registry,
        _qschool_scoreboard(),
        as_of=date(2026, 12, 10),
        anchor="2026-12-10",
    )

    assert message.startswith("WARNING:")
    assert "no registry match" in message
    assert "Q-School" in message
    assert "Skipping refresh" in message


def test_unregistered_espn_event_refresh_exits_cleanly(monkeypatch, capsys):
    registry = PgaRegistry(season=2026, tournaments=(_tournament("us_open_2026"),))
    monkeypatch.setattr("scripts.refresh_pga_tournament.load_registry", lambda _path: registry)
    monkeypatch.setattr("scripts.refresh_pga_tournament.fetch_scoreboard", lambda: _qschool_scoreboard())
    monkeypatch.setattr(
        "scripts.refresh_pga_tournament._now_utc",
        lambda: datetime(2026, 12, 10, tzinfo=timezone.utc),
    )
    monkeypatch.setattr(sys, "argv", ["refresh_pga_tournament.py", "--dry-run"])

    def _must_not_run(*_args, **_kwargs):
        raise AssertionError("unregistered ESPN event must not grade or publish")

    monkeypatch.setattr("scripts.refresh_pga_tournament.export_dashboard", _must_not_run)
    monkeypatch.setattr("scripts.refresh_pga_tournament.run_pretournament_predictions", _must_not_run)
    monkeypatch.setattr("scripts.refresh_pga_tournament.sync_outputs", _must_not_run)

    refresh_pga_main()
    out = capsys.readouterr().out
    assert "WARNING:" in out
    assert "Q-School" in out
    assert "Skipping refresh" in out


def test_resolve_active_tournament_uses_pre_window_and_priority():
    low = _tournament("low", priority=1)
    high = _tournament("high", priority=100)
    registry = PgaRegistry(season=2026, tournaments=(low, high))

    assert resolve_active_tournament(registry, as_of=date(2026, 6, 16)).key == "high"
    assert resolve_active_tournament(registry, tournament_key="low", as_of=date(2026, 6, 16)).key == "low"
    assert resolve_active_tournament(registry, as_of=date(2026, 5, 1)) is None


def test_resolve_active_tournament_prefers_scoreboard_match_within_window():
    us_open = _tournament("us_open_2026", priority=100)
    other = PgaTournament(
        key="travelers_2026",
        name="Travelers Championship",
        season=2026,
        course="TPC River Highlands",
        par=70,
        start_date=date(2026, 6, 18),
        end_date=date(2026, 6, 21),
        espn_match=("Travelers Championship",),
        priority=1,
    )
    scoreboard = {"events": [{"name": "Travelers Championship", "competitions": [{"status": {"type": {}}, "competitors": []}]}]}
    registry = PgaRegistry(season=2026, tournaments=(us_open, other))

    assert resolve_active_tournament(registry, as_of=date(2026, 6, 19), scoreboard=scoreboard).key == "travelers_2026"


def test_infer_phase_maps_pre_live_post_and_completed_leaderboard():
    tournament = _tournament("us_open_2026")

    assert infer_phase(tournament, as_of=date(2026, 6, 17)) == "pre"
    assert infer_phase(tournament, as_of=date(2026, 6, 19)) == "live"
    assert infer_phase(tournament, as_of=date(2026, 6, 22)) == "post"
    assert (
        infer_phase(
            tournament,
            as_of=date(2026, 6, 21),
            leaderboard={"isCompleted": True, "currentRound": 4},
        )
        == "post"
    )
    assert event_status_for_phase("live") == "in_progress"


def test_fetch_live_leaderboard_selects_matched_espn_event():
    scoreboard = {
        "events": [
            {
                "name": "Travelers Championship",
                "competitions": [{"status": {"period": 1, "type": {"description": "In Progress"}}, "competitors": []}],
            },
            {
                "name": "U.S. Open Championship",
                "date": "2026-06-18T12:00Z",
                "competitions": [
                    {
                        "status": {"period": 2, "type": {"description": "In Progress", "state": "in", "completed": False}},
                        "competitors": [
                            {
                                "athlete": {"displayName": "Test Player"},
                                "score": "-3",
                                "linescores": [{"period": 1, "value": 67}],
                                "status": {"displayThru": "4", "type": {"description": "Active"}},
                            }
                        ],
                    }
                ],
            },
        ]
    }

    leaderboard = fetch_live_leaderboard(espn_match=("US Open",), scoreboard=scoreboard)

    assert leaderboard is not None
    assert leaderboard["event"] == "U.S. Open Championship"
    assert leaderboard["players"][0]["player"] == "Test Player"
    assert leaderboard["players"][0]["positionDisplay"] == "1"
    assert leaderboard["players"][0]["roundHoles"][1] == 0


def test_core_event_adapter_normalizes_status_scores_rounds_and_names(monkeypatch):
    root_url = "https://sports.core.api.espn.com/v2/sports/golf/leagues/pga/events/42?lang=en&region=us"
    payloads = {
        root_url: {
            "id": "42",
            "name": "Core Open",
            "date": "2026-06-18T04:00Z",
            "endDate": "2026-06-21T04:00Z",
            "competitions": [
                {
                    "id": "42",
                    "date": "2026-06-18T04:00Z",
                    "status": {"period": 2, "type": {"state": "in", "completed": False, "description": "In Progress"}},
                    "competitors": [
                        {
                            "id": "1",
                            "athlete": {"$ref": "https://core.test/athlete/1"},
                            "status": {"$ref": "https://core.test/status/1"},
                            "score": {"$ref": "https://core.test/score/1"},
                            "linescores": {"$ref": "https://core.test/lines/1"},
                        },
                        {
                            "id": "2",
                            "athlete": {"$ref": "https://core.test/athlete/2"},
                            "status": {"$ref": "https://core.test/status/2"},
                            "score": {"$ref": "https://core.test/score/2"},
                            "linescores": {"$ref": "https://core.test/lines/2"},
                        },
                    ],
                }
            ],
        },
        "https://core.test/athlete/1": {"displayName": "First Player", "fullName": "First Player"},
        "https://core.test/athlete/2": {"displayName": "Second Player", "fullName": "Second Player"},
        "https://core.test/status/1": {
            "thru": 18,
            "position": {"displayName": "1"},
            "type": {"state": "in", "completed": False, "description": "Active"},
        },
        "https://core.test/status/2": {
            "thru": 18,
            "position": {"displayName": "2"},
            "type": {"state": "in", "completed": False, "description": "Active"},
        },
        "https://core.test/score/1": {"displayValue": "-3", "completedRoundsDisplayValue": "-3"},
        "https://core.test/score/2": {"displayValue": "E", "completedRoundsDisplayValue": "E"},
        "https://core.test/lines/1": {"items": [{"period": 1, "value": 67, "linescores": [{}] * 18}]},
        "https://core.test/lines/2": {"items": [{"period": 1, "value": 70, "linescores": [{}] * 18}]},
    }

    monkeypatch.setattr(live_leaderboard_module, "_fetch_json", lambda url, *, timeout: payloads[url])

    event = fetch_core_event("42", min_players=2, max_workers=2)
    leaderboard = live_leaderboard_module.parse_leaderboard_event(event)

    assert event["name"] == "Core Open"
    assert leaderboard is not None
    assert leaderboard["currentRound"] == 2
    assert leaderboard["players"][0]["player"] == "First Player"
    assert leaderboard["players"][0]["toPar"] == "-3"
    assert leaderboard["players"][0]["rounds"] == {1: 67}
    assert leaderboard["players"][0]["thru"] == "18"
    assert rounds_completed_from_leaderboard(leaderboard) == 1


def test_site_403_falls_back_to_core_event(monkeypatch):
    core_event = {"name": "Core Open", "competitions": [{"competitors": [{"athlete": {"displayName": "Player"}}]}]}
    core_leaderboard = {"event": "Core Open", "players": [{"player": "Player"}]}

    monkeypatch.setattr(
        live_leaderboard_module,
        "fetch_scoreboard",
        lambda **kwargs: (_ for _ in ()).throw(EspnScoreboardError("403 Forbidden")),
    )
    monkeypatch.setattr(
        live_leaderboard_module,
        "fetch_core_leaderboard",
        lambda event_id, **kwargs: (core_event, core_leaderboard),
    )

    event, leaderboard = fetch_leaderboard_event(espn_match=("Core Open",), espn_event_id="42")

    assert event == core_event
    assert leaderboard == core_leaderboard


def test_total_espn_outage_preserves_last_good_output():
    assert _should_preserve_last_good_output("live", None) is True
    assert _should_preserve_last_good_output("post", None) is True
    assert _should_preserve_last_good_output("pre", None) is False
    assert _should_preserve_last_good_output("live", {"players": []}) is False


def test_rounds_completed_detection_handles_in_progress_and_complete_statuses():
    full_round_players = [
        {"player": "A", "toPar": "-2", "rounds": {1: 68, 2: 70, 3: 71, 4: 72}, "roundHoles": {1: 18, 2: 18, 3: 18, 4: 18}},
        {"player": "B", "toPar": "+1", "rounds": {1: 71, 2: 70, 3: 70, 4: 72}, "roundHoles": {1: 18, 2: 18, 3: 18, 4: 18}},
    ]
    assert rounds_completed_from_leaderboard(
        {"currentRound": 2, "status": "In Progress", "players": full_round_players},
        total_rounds=4,
    ) == 1
    assert rounds_completed_from_leaderboard(
        {"currentRound": 2, "status": "Round 2 Complete", "players": full_round_players},
        total_rounds=4,
    ) == 2
    assert rounds_completed_from_leaderboard(
        {"currentRound": 4, "isCompleted": True, "players": full_round_players},
        total_rounds=4,
    ) == 4


def test_rounds_completed_waits_for_full_completed_round_scores():
    leaderboard = {
        "currentRound": 2,
        "status": "In Progress",
        "players": [
            {"player": "A", "toPar": "-2", "rounds": {1: 68}, "roundHoles": {1: 18}},
            {"player": "B", "toPar": "+7", "rounds": {1: 46}, "roundHoles": {1: 10}},
        ],
    }

    assert rounds_completed_from_leaderboard(leaderboard, total_rounds=4) == 0


def test_cut_is_applied_only_after_configured_cut_round():
    players = [
        {"player": "A", "toPar": "-3", "totalStrokes": 137},
        {"player": "B", "toPar": "-1", "totalStrokes": 139},
        {"player": "C", "toPar": "-1", "totalStrokes": 139},
        {"player": "D", "toPar": "+2", "totalStrokes": 142},
    ]

    active_r1, out_r1, cut_line_r1, cut_applied_r1 = active_players_for_round_state(
        players,
        rounds_completed=1,
        cut_after_round=2,
        cut_size=2,
    )
    assert [row["player"] for row in active_r1] == ["A", "B", "C", "D"]
    assert out_r1 == []
    assert cut_line_r1 is None
    assert cut_applied_r1 is False

    active_r2, out_r2, cut_line_r2, cut_applied_r2 = active_players_for_round_state(
        players,
        rounds_completed=2,
        cut_after_round=2,
        cut_size=2,
    )
    assert [row["player"] for row in active_r2] == ["A", "B", "C"]
    assert [row["player"] for row in out_r2] == ["D"]
    assert cut_line_r2 == -1
    assert cut_applied_r2 is True


def test_no_cut_event_keeps_all_players_active_through_all_rounds():
    """Regression test: no-cut events (like Tour Championship) should keep all players active after any round."""
    players = [
        {"player": "Player 1", "toPar": "-10", "totalStrokes": 130},
        {"player": "Player 2", "toPar": "-5", "totalStrokes": 135},
        {"player": "Player 30", "toPar": "+8", "totalStrokes": 148},
    ]
    
    # No-cut event: cut_after_round > total_rounds (e.g. 999)
    for round_no in [1, 2, 3]:
        active, out, cut_line, cut_applied = active_players_for_round_state(
            players,
            rounds_completed=round_no,
            cut_after_round=999,
            cut_size=30,
        )
        assert len(active) == 3, f"Round {round_no}: all players should remain active"
        assert len(out) == 0, f"Round {round_no}: no players should be cut"
        assert cut_line is None, f"Round {round_no}: no cut line should exist"
        assert cut_applied is False, f"Round {round_no}: cut should never be applied"


def test_rounds_completed_detects_r2_complete_when_r3_in_progress():
    """Regression test: R2 complete with R3 in progress should return 2, not 0.
    
    This test reproduces the Tour Championship R3 Saturday issue where J.J. Spaun
    withdrew after 5 holes of R1 with status="Withdrawn" but toPar="+4" (not "WD").
    Without checking the status field, he blocks R2 from being detected as complete.
    """
    leaderboard = {
        "currentRound": 3,
        "status": "In Progress",
        "players": [
            # Mix of players: some started R3, some haven't
            {"player": "Ryan Gerard", "toPar": "-10", "status": "Scheduled", "rounds": {"1": 65, "2": 65, "3": 0}, "roundHoles": {"1": 18, "2": 18, "3": 0}},
            {"player": "Tommy Fleetwood", "toPar": "-9", "status": "In Progress", "rounds": {"1": 66, "2": 65, "3": 67}, "roundHoles": {"1": 18, "2": 18, "3": 4}},
            {"player": "Scottie Scheffler", "toPar": "-8", "status": "Scheduled", "rounds": {"1": 66, "2": 66, "3": 0}, "roundHoles": {"1": 18, "2": 18, "3": 0}},
            # Player withdrew mid-R1 with incomplete data
            {"player": "J.J. Spaun", "toPar": "+4", "status": "Withdrawn", "rounds": {"1": 23, "2": 0}, "roundHoles": {"1": 5, "2": 0}},
        ],
    }
    
    assert rounds_completed_from_leaderboard(leaderboard, total_rounds=4) == 2


def test_export_fails_when_completed_round_with_no_midtournament_predictions():
    """Regression test: export must fail if rounds are complete but predictions aren't updated.
    
    This prevents silently publishing stale pre-tournament predictions during live phases.
    """
    import tempfile
    import json
    import subprocess
    from pathlib import Path
    
    with tempfile.TemporaryDirectory() as tmpdir:
        tmppath = Path(tmpdir)
        pred_csv = tmppath / "predictions.csv"
        pred_meta = tmppath / "predictions.meta.json"
        out_json = tmppath / "output.json"
        
        # Write pre-tournament predictions (no rounds_completed markers)
        pred_csv.write_text(
            "player,best_calibrated_target_win_prob,best_calibrated_target_top10_prob\n"
            "Scottie Scheffler,0.14,0.45\n"
            "Rory McIlroy,0.09,0.38\n"
        )
        pred_meta.write_text(json.dumps({"generated_at": "2026-08-25T13:44:50Z", "model": "baseline"}))
        
        # Create a leaderboard snapshot with completed rounds
        leaderboard_json = tmppath / "leaderboard.json"
        leaderboard_json.write_text(json.dumps({
            "event": {"name": "Tour Championship"},
            "competition": {},
            "leaderboard": {
                "currentRound": 3,
                "status": "In Progress",
                "players": [
                    {"player": "Scottie Scheffler", "toPar": "-8", "status": "Scheduled",
                     "rounds": {"1": 66, "2": 66, "3": 0}, "roundHoles": {"1": 18, "2": 18, "3": 0}},
                ],
            },
        }))
        
        # Try to export - should fail
        cmd = [
            sys.executable,
            "scripts/export_pga_tournament_dashboard.py",
            "--pred-csv", str(pred_csv),
            "--out", str(out_json),
            "--tournament-key", "tour_championship_2026",
            "--event-name", "Tour Championship",
            "--season", "2026",
            "--course-name", "East Lake",
            "--course-par", "70",
            "--start-date", "2026-08-28",
            "--end-date", "2026-08-31",
            "--status", "in_progress",
            "--leaderboard-json", str(leaderboard_json),
            "--skip-odds",
        ]
        
        result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        
        assert result.returncode != 0, "Export should fail when round is complete but no midtournament data"
        assert "VALIDATION FAILURE" in result.stderr or "VALIDATION FAILURE" in result.stdout


def _write_round_artifacts(
    tmp_path: Path,
    tournament_key: str,
    *,
    rounds_completed: int,
    include_csv: bool = True,
    published_rounds: int | None = None,
    published_event_key: str | None = None,
) -> tuple[Path, Path]:
    base_csv = tmp_path / f"{tournament_key}_midtournament.csv"
    if include_csv:
        round_csv = tmp_path / f"{tournament_key}_midtournament_R{rounds_completed}.csv"
        round_meta = tmp_path / f"{tournament_key}_midtournament_R{rounds_completed}.meta.json"
        round_csv.write_text("player,sim_win_pct\nChandler Blanchet,21.738\n")
        round_meta.write_text(
            json.dumps(
                {
                    "round_state_key": f"{tournament_key}:R{rounds_completed}",
                    "rounds_completed": rounds_completed,
                    "score_source": "espn_completed_round_scores_v1",
                    "type": "midtournament",
                }
            )
        )
    published = tmp_path / "current.json"
    pub_rounds = rounds_completed if published_rounds is None else published_rounds
    event_key = tournament_key if published_event_key is None else published_event_key
    payload = {
        "event": {"eventKey": event_key, "name": "Butterfield Bermuda Championship"},
        "predictions": [
            {
                "player": "Chandler Blanchet",
                "best_calibrated_target_win_prob": 0.21738 if pub_rounds else 0.00876,
                "rounds_completed": pub_rounds or None,
            }
        ],
    }
    if pub_rounds:
        payload["midtournament"] = {
            "meta": {
                "round_state_key": f"{event_key}:R{pub_rounds}",
                "rounds_completed": pub_rounds,
                "score_source": "espn_completed_round_scores_v1",
            },
            "predictions": [{"player": "Chandler Blanchet", "sim_win_pct": 21.738, "r1": 62}],
        }
    published.write_text(json.dumps(payload))
    return base_csv, published


def test_live_validator_passes_when_round_already_processed_and_published(tmp_path):
    tournament = _tournament("butterfield_bermuda_championship_2026")
    base_csv, published = _write_round_artifacts(tmp_path, tournament.key, rounds_completed=1)

    assert published_round_predictions_exist(
        tournament,
        1,
        midtournament_csv=base_csv,
        published_json_paths=(published,),
    )
    validate_live_midtournament_or_raise(
        rounds_completed=1,
        sims_ran=False,
        published_for_round=True,
    )


def test_live_validator_fails_when_round_processed_but_published_rows_missing(tmp_path):
    tournament = _tournament("butterfield_bermuda_championship_2026")
    base_csv, published = _write_round_artifacts(
        tmp_path,
        tournament.key,
        rounds_completed=1,
        published_rounds=0,
    )

    assert published_round_predictions_exist(
        tournament,
        1,
        midtournament_csv=base_csv,
        published_json_paths=(published,),
    ) is False
    with pytest.raises(SystemExit, match="VALIDATION FAILURE"):
        validate_live_midtournament_or_raise(
            rounds_completed=1,
            sims_ran=False,
            published_for_round=False,
        )


def test_live_validator_passes_when_sim_ran_fresh(tmp_path):
    tournament = _tournament("butterfield_bermuda_championship_2026")
    base_csv, published = _write_round_artifacts(
        tmp_path,
        tournament.key,
        rounds_completed=1,
        include_csv=False,
        published_rounds=0,
    )

    assert published_round_predictions_exist(
        tournament,
        1,
        midtournament_csv=base_csv,
        published_json_paths=(published,),
    ) is False
    validate_live_midtournament_or_raise(
        rounds_completed=1,
        sims_ran=True,
        published_for_round=False,
    )


def test_twenty_player_invitational_field_is_accepted():
    assert DEFAULT_MIN_FIELD_PLAYERS == 12
    require_min_field_players(20)
    require_min_field_players(12)


def test_tiny_or_empty_field_is_rejected():
    with pytest.raises(SystemExit, match="Expected at least 12 ESPN field players; got 0"):
        require_min_field_players(0)
    with pytest.raises(SystemExit, match="Expected at least 12 ESPN field players; got 3"):
        require_min_field_players(3)
    with pytest.raises(SystemExit, match="Expected at least 12 ESPN field players; got 11"):
        require_min_field_players(11)


def _field_players(count: int) -> list[dict]:
    return [
        {
            "player_id": str(i),
            "player": f"Player {i}",
            "first_name": "Player",
            "last_name": str(i),
            "country": None,
            "country_code": None,
            "amateur": False,
            "past_champion": False,
            "content_url": None,
        }
        for i in range(count)
    ]


def test_fetch_pga_field_main_accepts_hero_sized_field(tmp_path, monkeypatch):
    json_out = tmp_path / "hero_world_challenge_2026_field.json"
    text_out = tmp_path / "hero_world_challenge_2026_field.txt"
    monkeypatch.setattr(
        fetch_pga_field_module,
        "fetch_field",
        lambda *_args, **_kwargs: ({"event_name": "Hero World Challenge"}, _field_players(20)),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fetch_pga_field.py",
            "--event-id",
            "401850982",
            "--event-key",
            "hero_world_challenge_2026",
            "--json-out",
            str(json_out),
            "--text-out",
            str(text_out),
        ],
    )

    fetch_pga_field_module.main()
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["field_size"] == 20
    assert len(text_out.read_text(encoding="utf-8").strip().splitlines()) == 20


def test_fetch_pga_field_main_rejects_empty_field(tmp_path, monkeypatch):
    json_out = tmp_path / "broken_field.json"
    text_out = tmp_path / "broken_field.txt"
    monkeypatch.setattr(
        fetch_pga_field_module,
        "fetch_field",
        lambda *_args, **_kwargs: ({"event_name": "Broken"}, []),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fetch_pga_field.py",
            "--event-id",
            "401850982",
            "--json-out",
            str(json_out),
            "--text-out",
            str(text_out),
        ],
    )

    with pytest.raises(SystemExit, match="Expected at least 12 ESPN field players; got 0"):
        fetch_pga_field_module.main()
    assert not json_out.exists()
