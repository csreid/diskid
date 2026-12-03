import os
import time

from diskid.identify import (
    DiscResult, EpisodeRef, FileResult, Show, ShowNotFoundError,
)
from diskid.watch import DiscWatcher, WatchConfig, fingerprint

SHOW = Show(1, "Test Show")


class StubIdentifier:
    """identify_disc 'identifies' every file as consecutive episodes."""
    def __init__(self, fail=None):
        self.calls = []
        self.fail = fail

    def identify_disc(self, directory, show=None):
        self.calls.append(directory)
        if self.fail:
            raise self.fail
        files = []
        for i, p in enumerate(sorted(q for q in directory.rglob("*") if q.is_file()), 1):
            ref = EpisodeRef(1, i, 1, i, "imdb")
            files.append(FileResult(
                path=p, status="identified", show=SHOW, episode=ref,
                target_path=p.with_name(f"Test Show - S01E{i:02d}{p.suffix}")))
        return DiscResult(directory, SHOW, files)


def make_disc(root, name="Test Show (2020)", files=("title_t00.mkv", "title_t01.mkv"), age=1000):
    d = root / name
    d.mkdir()
    for f in files:
        (d / f).write_bytes(b"x" * 10)
    old = time.time() - age
    for p in [*d.iterdir(), d]:
        os.utime(p, (old, old))
    return d


def watcher(tmp_path, ident, **cfg):
    watch = tmp_path / "completed"
    watch.mkdir(exist_ok=True)
    return watch, DiscWatcher(ident, WatchConfig(watch, tmp_path / "state", settle=60, **cfg))


def test_processes_settled_disc_once(tmp_path):
    ident = StubIdentifier()
    watch, w = watcher(tmp_path, ident)
    disc = make_disc(watch)
    assert w.scan_once() == 1
    assert sorted(p.name for p in disc.iterdir()) == [
        "Test Show - S01E01.mkv", "Test Show - S01E02.mkv"]
    assert w.scan_once() == 0 and len(ident.calls) == 1   # fingerprint unchanged
    assert list((tmp_path / "state" / "reports").glob("*.json"))


def test_state_survives_restart(tmp_path):
    ident = StubIdentifier()
    watch, w = watcher(tmp_path, ident)
    make_disc(watch)
    w.scan_once()
    _, w2 = watcher(tmp_path, ident)
    assert w2.scan_once() == 0 and len(ident.calls) == 1


def test_waits_for_disc_to_settle(tmp_path):
    ident = StubIdentifier()
    watch, w = watcher(tmp_path, ident)
    make_disc(watch, age=5)          # modified 5s ago, settle is 60
    assert w.scan_once() == 0 and not ident.calls


def test_reprocesses_when_contents_change(tmp_path):
    ident = StubIdentifier()
    watch, w = watcher(tmp_path, ident)
    disc = make_disc(watch)
    w.scan_once()
    new = disc / "title_t05.mkv"
    new.write_bytes(b"y")
    old = time.time() - 1000
    os.utime(new, (old, old)); os.utime(disc, (old, old))
    assert w.scan_once() == 1 and len(ident.calls) == 2


def test_dry_run_renames_nothing(tmp_path):
    watch, w = watcher(tmp_path, StubIdentifier(), dry_run=True)
    disc = make_disc(watch)
    before = fingerprint(disc)
    assert w.scan_once() == 1
    assert fingerprint(disc) == before


def test_no_show_is_recorded_not_retried(tmp_path):
    ident = StubIdentifier(fail=ShowNotFoundError("nope"))
    watch, w = watcher(tmp_path, ident)
    make_disc(watch, name="Some Movie (1999)")
    w.scan_once(); w.scan_once()
    assert len(ident.calls) == 1


def test_transient_error_retries_later_not_every_scan(tmp_path):
    ident = StubIdentifier(fail=OSError("network down"))
    watch, w = watcher(tmp_path, ident)
    make_disc(watch)
    w.scan_once(); w.scan_once()
    assert len(ident.calls) == 1            # backed off, not hot-looping
    assert not w._state                      # and not recorded as done


def test_ignores_hidden_dirs_and_loose_files(tmp_path):
    ident = StubIdentifier()
    watch, w = watcher(tmp_path, ident)
    make_disc(watch, name=".incomplete")
    (watch / "stray.mkv").write_bytes(b"x")
    assert w.scan_once() == 0 and not ident.calls


def _events(tmp_path):
    import json
    p = tmp_path / "state" / "events.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines()]


def test_dry_run_saves_plan_that_apply_can_carry_out_later(tmp_path):
    from diskid import cache
    from diskid.eventlog import EventLog
    ident = StubIdentifier()
    watch, w = watcher(tmp_path, ident, dry_run=True)
    disc = make_disc(watch)
    w.scan_once()
    (plan,) = cache.list_plans(tmp_path / "state")
    assert plan["dry_run"] and plan["applied"] is None and len(plan["entries"]) == 2
    assert plan["entries"][0]["episode"] == "S01E01" and plan["entries"][0]["size"] == 10
    # later, with no identification at all:
    loaded = cache.load_mapping(plan["id"], tmp_path / "state")
    results = cache.apply_plan(loaded, EventLog(tmp_path / "state" / "events.jsonl"))
    assert all(r["renamed"] for r in results) and len(ident.calls) == 1
    assert sorted(p.name for p in disc.iterdir()) == [
        "Test Show - S01E01.mkv", "Test Show - S01E02.mkv"]
    assert cache.load_mapping(plan["id"], tmp_path / "state")["applied"]["results"]
    kinds = [e["event"] for e in _events(tmp_path)]
    assert kinds.count("file_moved") == 2 and "plan_applied" in kinds and "disc_processed" in kinds


def test_apply_refuses_a_file_that_changed_since_planning(tmp_path):
    from diskid import cache
    watch, w = watcher(tmp_path, StubIdentifier(), dry_run=True)
    disc = make_disc(watch)
    w.scan_once()
    (disc / "title_t00.mkv").write_bytes(b"re-ripped, different size")
    plan = cache.list_plans(tmp_path / "state")[0]
    results = {r["file"].split("/")[-1]: r for r in cache.apply_plan(plan)}
    assert results["title_t00.mkv"]["reason"].startswith("source changed")
    assert results["title_t01.mkv"]["renamed"]


def test_live_run_logs_events_and_prunes_empty_dirs(tmp_path):
    ident = StubIdentifier()
    out = tmp_path / "library"
    ident_files = ident.identify_disc

    def to_library(directory, show=None):
        d = ident_files(directory, show)
        from dataclasses import replace
        return DiscResult(d.directory, d.show, [
            replace(f, target_path=out / "Test Show" / f.target_path.name) for f in d.files])

    ident.identify_disc = to_library
    watch, w = watcher(tmp_path, ident)
    disc = make_disc(watch)
    w.scan_once()
    assert sorted(p.name for p in (out / "Test Show").iterdir()) == [
        "Test Show - S01E01.mkv", "Test Show - S01E02.mkv"]
    assert not disc.exists()                       # emptied by the move, pruned
    assert [e["event"] for e in _events(tmp_path)].count("file_moved") == 2


def test_clean_label():
    from diskid.arm import clean_label
    assert clean_label("Orange_is_the_New_Black_Season_1_Disc_1") == "Orange Is the New Black".replace("Is", "is")
    assert clean_label("FIREFLY_D2") == "FIREFLY"
    assert clean_label("THE_WIRE_S3_DISC_2") == "THE WIRE"
    assert clean_label("Seinfeld Season 4") == "Seinfeld"
    assert clean_label("HGG0NNM1") == "HGG0NNM1"
    assert clean_label("Season_1") is None


def test_label_lookup_uses_last_two_path_components(tmp_path):
    import sqlite3
    from diskid.arm import show_hint
    db = tmp_path / "arm.db"
    con = sqlite3.connect(db)
    con.execute("create table job (job_id integer, label text, path text)")
    con.executemany("insert into job values (?,?,?)", [
        (1, "OLD_LABEL", "/home/arm/media/unidentified/None (None)"),
        (2, "Orange_is_the_New_Black_Season_1_Disc_1", "/home/arm/media/unidentified/None (None)"),
        (3, "MOVIE", "/home/arm/media/movies/None (None)"),
    ])
    con.commit(); con.close()
    host = tmp_path / "srv" / "unidentified" / "None (None)"
    assert show_hint(db, host) == "Orange is the New Black"       # newest job wins
    assert show_hint(db, tmp_path / "srv" / "tv" / "X") is None
    assert show_hint(tmp_path / "missing.db", host) is None


def test_placeholder_label_falls_back_to_the_job_title(tmp_path):
    """ARM stores the literal 'not identified' when it can't read the volume label."""
    import sqlite3
    from diskid.arm import show_hint
    db = tmp_path / "arm.db"
    con = sqlite3.connect(db)
    con.execute("create table job (job_id integer, label text, title text, path text)")
    con.executemany("insert into job values (?,?,?,?)", [
        (1, "not identified", "A-Parks-and-Recreation-Special", "/home/arm/media/movies/A (2020)_1"),
        (2, "30_ROCK", "Barbie-in-Rock-N-Royals", "/home/arm/media/movies/B (2015)_2"),   # real label wins
        (3, "not identified", "not identified", "/home/arm/media/movies/C (2020)_3"),
        (4, "", None, "/home/arm/media/movies/D (2020)_4"),
    ])
    con.commit(); con.close()
    root = tmp_path / "srv" / "movies"
    assert show_hint(db, root / "A (2020)_1") == "A Parks and Recreation Special"
    assert show_hint(db, root / "B (2015)_2") == "30 ROCK"
    assert show_hint(db, root / "C (2020)_3") is None
    assert show_hint(db, root / "D (2020)_4") is None


def test_watch_passes_arm_hint(tmp_path):
    import sqlite3
    db = tmp_path / "arm.db"
    con = sqlite3.connect(db)
    con.execute("create table job (job_id integer, label text, path text)")
    con.execute("insert into job values (1,'Test_Show_Season_1_Disc_2','/home/arm/media/completed/None (None)')")
    con.commit(); con.close()

    class Hinted(StubIdentifier):
        def identify_disc(self, directory, show=None, hint=None):
            self.hint = hint
            return super().identify_disc(directory, show)

    ident = Hinted()
    watch, w = watcher(tmp_path, ident, dry_run=True, arm_db=db)
    make_disc(watch, name="None (None)")
    # the watch dir here is `completed`, matching the DB's tail
    assert w.scan_once() == 1 and ident.hint == "Test Show"


def test_watches_several_roots_and_skips_missing_ones(tmp_path):
    ident = StubIdentifier()
    tv, un, missing = tmp_path / "tv", tmp_path / "unidentified", tmp_path / "movies"
    tv.mkdir(); un.mkdir()
    make_disc(tv, name="Show A (2020)")
    make_disc(un, name="None (None)")
    w = DiscWatcher(ident, WatchConfig([tv, un, missing], tmp_path / "state", settle=60))
    assert w.scan_once() == 2 and len(ident.calls) == 2


def test_classify_cases():
    from diskid.triage import classify
    m = 60
    assert classify([142 * m, 44 * m, 20 * m, 9 * m], claimed_runtime_min=145).kind == "movie"
    assert classify([142 * m, 44 * m, 20 * m, 9 * m]).kind == "movie"        # feature, no claim
    assert classify([93 * m]).kind == "movie"                                  # single title
    eps = [22 * m, 21.5 * m, 22 * m, 21 * m, 22 * m, 12 * m, 5 * m]
    assert classify(eps, claimed_runtime_min=85).kind == "tv"                  # the 30 Rock disc
    assert classify(eps).kind == "tv"                                          # even with no claim
    assert classify([22 * m, 43 * m], claimed_runtime_min=85).kind == "review"  # off, not episodic
    assert classify([22 * m, 22 * m, 22 * m], claimed_runtime_min=22).kind == "movie"  # claim fits
    assert classify([]).kind == "movie"


def test_classify_ignores_a_play_all_title():
    """The Parks & Rec discs: a 'play all' file that is the sum of the first episodes."""
    from diskid.triage import classify, play_all_files
    m = 60
    disc1 = [156.5, 21.6, 21.4, 21.8, 21.6, 21.5, 21.8, 26.8, 22.9]
    disc2 = [151.0, 21.6, 21.6, 21.6, 21.6, 21.5, 21.5, 21.6, 53.3, 12.4, 11.0]
    disc3 = [129.9, 21.7, 21.6, 21.6, 21.6, 21.8, 21.6, 27.4, 42.8, 11.5]
    for disc in (disc1, disc2, disc3):
        v = classify([d * m for d in disc], claimed_runtime_min=25)
        assert v.kind == "tv" and "play-all" in v.reason, v
    assert play_all_files(disc1) == [156.5]
    # without the play-all file the old rule would have said 'review'
    assert classify([156.5 * m, 21.6 * m, 21.4 * m, 21.8 * m, 26.8 * m], 25).kind == "review"


def test_play_all_needs_a_real_sum():
    from diskid.triage import classify, play_all_files
    m = 60
    # a feature with extras that don't add up to it is not a play-all disc
    assert play_all_files([120, 31, 9, 14, 6]) == []
    assert classify([120 * m, 31 * m, 9 * m, 14 * m, 6 * m]).kind == "movie"
    # two parts are not enough to call a file 'play all'
    assert play_all_files([45, 22, 23]) == []
    # a long file that matches the claimed runtime is still a movie, whatever it sums to
    assert classify([88 * m, 22 * m, 22 * m, 22 * m, 22 * m], claimed_runtime_min=88).kind == "movie"


def test_triage_dir_only_tv_shaped_discs_proceed(tmp_path, monkeypatch):
    import diskid.watch as watch_mod
    durations = {}
    monkeypatch.setattr(watch_mod.audio, "probe_duration", lambda p: durations[p.parent.name][p.name])
    movies = tmp_path / "movies"
    movies.mkdir()
    tv_disc = make_disc(movies, name="Barbie (2015)", files=("a.mkv", "b.mkv", "c.mkv", "d.mkv"))
    film = make_disc(movies, name="Big Film (1999)", files=("main.mkv", "extra.mkv"))
    durations["Barbie (2015)"] = {n: 1320.0 for n in ("a.mkv", "b.mkv", "c.mkv", "d.mkv")}
    durations["Big Film (1999)"] = {"main.mkv": 7200.0, "extra.mkv": 600.0}
    ident = StubIdentifier()
    w = DiscWatcher(ident, WatchConfig([], tmp_path / "state", settle=60, dry_run=True,
                                       triage_dirs=[movies]))
    assert w.scan_once() == 1
    assert ident.calls == [tv_disc]                       # only the TV-shaped disc
    assert w._state[str(film)]["outcome"] == "triage_movie"
    assert w.scan_once() == 0 and len(ident.calls) == 1   # neither is retried
    kinds = [(e["event"], e.get("verdict")) for e in _events(tmp_path)]
    assert ("disc_triaged", "tv") in kinds and ("disc_triaged", "movie") in kinds
