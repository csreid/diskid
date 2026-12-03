"""The web UI over real HTTP (a live server on a free port), with a fake identifier."""

import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from diskid import cache, web
from diskid.identify import EpisodeRef, FileResult, Show
from diskid.jobs import RerunManager
from diskid.match import ConsensusScore

SHOW = Show(1, "Test Show")


class FakeIdentifier:
    """identify_file 'finds' S01E03 at 0.999 after however many clips it was allowed."""
    def __init__(self):
        self.config = type("C", (), {})()
        self.progress = None
        self.seen_max_clips = None

    def identify_file(self, path, show=None, **_):
        import dataclasses as dc
        self.seen_max_clips = getattr(self.config, "max_clips", None)
        ref = EpisodeRef(1, 3, 1, 3, "imdb")
        return FileResult(path=path, status="identified", show=SHOW, episode=ref, clips_used=12,
                          candidates=[ConsensusScore(1, 3, 0.999, 0.0, 12, 3)],
                          target_path=path.with_name("Test Show - S01E03.mkv"))


@pytest.fixture
def env(tmp_path):
    import dataclasses
    state = tmp_path / "state"
    # the fake config must support dataclasses.replace in the rerun worker
    @dataclasses.dataclass(frozen=True)
    class Cfg:
        max_clips: int = 10
        min_clips: int = 3
    ident = FakeIdentifier()
    ident.config = Cfg()
    ctx = web.UiContext(
        state_dir=state, folders=[tmp_path / "staging"], reruns=RerunManager(ident, state),
        calibration_log=state / "calibration.jsonl")
    return tmp_path, state, ctx, ident


def make_plan(tmp_path, state, specs, show="Test Show"):
    """specs: (filename, confident, score). Returns (plan id, [source paths])."""
    d = tmp_path / "staging" / "Disc"
    d.mkdir(parents=True, exist_ok=True)
    entries, paths = [], []
    for i, (name, ok, score) in enumerate(specs, 1):
        f = d / name
        f.write_bytes(b"x" * 10)
        paths.append(f)
        entries.append(dict(
            file=str(f), target=str(tmp_path / "shows" / "Show (2020)" / "Season 01" /
                                    f"Show - S01E{i:02d}.mkv") if ok else None,
            confident=ok, status="identified" if ok else "uncertain",
            episode=f"S01E{i:02d}" if ok else None, score=score if ok else None,
            best_guess=f"S01E{i:02d}", best_score=score, size=10, calibration_id=f"obs{i}",
            imdb_episode=[1, i] if ok else None, warnings=[], error=None))
    return cache.save_mapping("test", show, entries, state_dir=state), paths


class Client:
    def __init__(self, base, headers=None):
        self.base = base
        self.headers = headers or {}

    def request(self, method, path, body=None, headers=None):
        hdrs = {**self.headers, **(headers or {})}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            hdrs = {"Content-Type": "application/json", "X-Diskid": "1", **hdrs}
        req = urllib.request.Request(self.base + path, data=data, method=method, headers=hdrs)
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read() or b"null"), dict(r.headers)
        except urllib.error.HTTPError as e:
            raw = e.read()
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                payload = raw.decode()
            return e.code, payload, dict(e.headers)

    def get(self, path, **kw):
        return self.request("GET", path, **kw)

    def post(self, path, body, **kw):
        return self.request("POST", path, body, **kw)

    def ok(self, method, path, body=None):
        status, payload, _ = self.request(method, path, body)
        assert status == 200, payload
        return payload


def serve(ctx, host="127.0.0.1"):
    server = web.make_server(ctx, host, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture
def client(env):
    _, _, ctx, _ = env
    server = serve(ctx)
    yield Client(f"http://127.0.0.1:{server.server_address[1]}")
    server.shutdown()
    server.server_close()


def overview(client):
    return client.ok("GET", "/api/overview")


def test_serves_the_page(client):
    req = urllib.request.Request(client.base + "/")
    with urllib.request.urlopen(req) as r:
        assert r.status == 200 and b"<title>diskid</title>" in r.read()
        assert "frame-ancestors 'none'" in r.headers["Content-Security-Policy"]


def test_refuses_a_network_bind_without_a_token(env):
    _, _, ctx, _ = env
    with pytest.raises(ValueError, match="without a token"):
        web.make_server(ctx, "0.0.0.0", 0)


def test_token_is_required_when_set_and_login_sets_a_cookie(env):
    _, _, ctx, _ = env
    ctx.token = "s3cret"
    server = serve(ctx)
    c = Client(f"http://127.0.0.1:{server.server_address[1]}")
    try:
        assert c.get("/api/overview")[0] == 401
        assert c.get("/api/overview", headers={"Authorization": "Bearer nope"})[0] == 401
        assert c.get("/api/overview", headers={"Authorization": "Bearer s3cret"})[0] == 200
        assert c.post("/api/login", {"token": "nope"})[0] == 401
        status, _, headers = c.post("/api/login", {"token": "s3cret"})
        cookie = headers["Set-Cookie"]
        assert status == 200 and "HttpOnly" in cookie and "SameSite=Strict" in cookie
        assert "s3cret" not in cookie
        jar = cookie.split(";")[0]
        assert c.get("/api/overview", headers={"Cookie": jar})[0] == 200
        assert c.get("/api/overview", headers={"Cookie": "diskid_session=forged"})[0] == 401
    finally:
        server.shutdown()
        server.server_close()


def test_posts_need_json_and_the_custom_header(env, client):
    tmp, state, *_ = env
    pid, (a,) = make_plan(tmp, state, [("a.mkv", True, 0.999)])
    sig = overview(client)["ready"][0]["signature"]
    # a cross-site form post can send neither the JSON content type nor X-Diskid
    req = urllib.request.Request(client.base + f"/api/plans/{pid}/apply",
                                 data=b"signature=x", method="POST",
                                 headers={"Content-Type": "application/x-www-form-urlencoded"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req)
    assert e.value.code == 415
    status, _, _ = client.request("POST", f"/api/plans/{pid}/apply",
                                  headers={"Content-Type": "application/json"})
    assert status == 403
    assert a.exists()
    assert client.ok("POST", f"/api/plans/{pid}/apply", {"signature": sig})["moved"] == 1


def test_loopback_without_a_token_rejects_a_foreign_host_header(client):
    assert client.get("/api/overview", headers={"Host": "evil.example:8765"})[0] == 421
    assert client.get("/api/overview", headers={"Host": "localhost:8765"})[0] == 200


def test_unsure_lists_only_files_still_unsure_and_on_disk(env, client):
    tmp, state, *_ = env
    pid, (a, b) = make_plan(tmp, state, [("a.mkv", False, 0.1), ("b.mkv", False, 0.2)])
    rows = overview(client)["uncertain"]
    assert {r["name"] for r in rows} == {"a.mkv", "b.mkv"} and f"{pid}.0" in {r["id"] for r in rows}
    b.unlink()                                   # moved/deleted: drops off
    assert [r["name"] for r in overview(client)["uncertain"]] == ["a.mkv"]
    # a newer plan where a.mkv is identified supersedes the old verdict
    cache.save_mapping("rerun", "Test Show", [dict(
        file=str(a), target=str(tmp / "t.mkv"), confident=True, status="identified",
        episode="S01E01", score=0.99, size=10, calibration_id="x", imdb_episode=[1, 1],
        warnings=[], error=None)], state_dir=state)
    assert overview(client)["uncertain"] == []


def test_file_detail_and_bad_ids_are_readable_errors(env, client):
    tmp, state, *_ = env
    pid, _ = make_plan(tmp, state, [("a.mkv", True, 0.999), ("b.mkv", False, 0.2)])
    f = client.ok("GET", f"/api/files/{pid}.1")
    assert f["name"] == "b.mkv" and not f["confident"] and f["best_guess"] == "S01E02"
    assert f["can_label"]
    status, err, _ = client.get("/api/files/deadbeef.0")
    assert status == 404 and "no plan" in err["error"]
    assert client.post("/api/files/nonsense/rerun", {"clips": 20})[0] == 404


def test_approve_moves_the_files_that_were_shown(env, client):
    tmp, state, *_ = env
    pid, (a, b) = make_plan(tmp, state, [("a.mkv", True, 0.999), ("b.mkv", True, 0.995)])
    (plan,) = overview(client)["ready"]
    assert plan["id"] == pid and len(plan["moves"]) == 2
    assert plan["moves"][0]["target"] == "Show (2020)/Season 01/Show - S01E01.mkv"
    assert a.exists()                                       # looking moves nothing
    status, err, _ = client.post(f"/api/plans/{pid}/apply", {"signature": "stale"})
    assert status == 409 and "changed since" in err["error"] and a.exists()
    out = client.ok("POST", f"/api/plans/{pid}/apply", {"signature": plan["signature"]})
    assert out["moved"] == 2 and not a.exists() and not b.exists()
    assert (tmp / "shows/Show (2020)/Season 01/Show - S01E01.mkv").exists()
    events = [json.loads(l) for l in (state / "events.jsonl").read_text().splitlines()]
    assert any(e["event"] == "ui_apply" and e["moved"] == 2 for e in events)
    assert overview(client)["ready"] == []
    status, err, _ = client.post(f"/api/plans/{pid}/apply", {"signature": plan["signature"]})
    assert status == 409 and "Nothing left" in err["error"]
    texts = [e["text"] for e in overview(client)["events"]]
    assert f"approved plan {pid}: 2 moved" in texts


def test_approve_refuses_if_files_changed_after_the_page_loaded(env, client):
    tmp, state, *_ = env
    pid, (a, b) = make_plan(tmp, state, [("a.mkv", True, 0.999), ("b.mkv", True, 0.999)])
    sig = overview(client)["ready"][0]["signature"]
    b.unlink()
    status, err, _ = client.post(f"/api/plans/{pid}/apply", {"signature": sig})
    assert status == 409 and "changed since" in err["error"] and a.exists()


def test_approve_refuses_a_plan_with_a_low_scoring_file(env, client):
    tmp, state, *_ = env
    pid, (a, _) = make_plan(tmp, state, [("a.mkv", True, 0.999), ("b.mkv", True, 0.95)])
    (plan,) = overview(client)["ready"]
    assert plan["blocked"] and "b.mkv" in plan["blocked"][0]
    status, err, _ = client.post(f"/api/plans/{pid}/apply", {"signature": plan["signature"]})
    assert status == 409 and "below the minimum" in err["error"] and a.exists()


def test_approve_never_overwrites_an_existing_target(env, client):
    tmp, state, *_ = env
    pid, (a, _) = make_plan(tmp, state, [("a.mkv", True, 0.999), ("b.mkv", True, 0.999)])
    existing = tmp / "shows/Show (2020)/Season 01/Show - S01E01.mkv"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"precious")
    (plan,) = overview(client)["ready"]
    assert len(plan["moves"]) == 1 and "target already exists" in plan["problems"][0]
    client.ok("POST", f"/api/plans/{pid}/apply", {"signature": plan["signature"]})
    assert existing.read_bytes() == b"precious" and a.exists()


def test_rerun_runs_in_the_background_and_writes_a_new_plan(env, client):
    tmp, state, ctx, ident = env
    pid, (a,) = make_plan(tmp, state, [("a.mkv", False, 0.001)])
    job = client.ok("POST", f"/api/files/{pid}.0/rerun", {"clips": 25})
    for _ in range(100):
        (j,) = [r for r in overview(client)["reruns"] if r["id"] == job["id"]]
        if j["status"] in ("done", "failed"):
            break
        time.sleep(0.05)
    assert j["status"] == "done" and "identified as S01E03" in j["summary"] and j["new_file_id"]
    assert ident.seen_max_clips == 25 and ident.config.max_clips == 10   # restored after
    assert a.exists()                                  # a rerun never moves anything
    status, err, _ = client.post(f"/api/files/{pid}.0/rerun", {"clips": 500})
    assert status == 404 and "clips must be between" in err["error"]
    assert client.post(f"/api/files/{pid}.0/rerun", {"clips": "lots"})[0] == 400


def test_label_writes_a_manual_label_for_the_files_observation(env, client):
    tmp, state, ctx, _ = env
    pid, _ = make_plan(tmp, state, [("a.mkv", False, 0.1)])
    out = client.ok("POST", f"/api/files/{pid}.0/label", {"episode": "s1e1"})
    assert out == {"labelled": "S01E01"}
    rec = json.loads(ctx.calibration_log.read_text().splitlines()[-1])
    assert rec == {**rec, "event": "label", "id": "obs1", "episode": [1, 1], "source": "manual"}
    assert client.post(f"/api/files/{pid}.0/label", {"episode": "nope"})[0] == 400


def test_a_rerun_plan_still_sees_its_disc_and_extras_is_not_shown_as_the_disc(env, client):
    """Reruns are one-file plans; their gap hint must come from the whole disc, and ARM's
    `extras/` subfolder must not be mistaken for a description of the file."""
    tmp, state, ctx, _ = env
    disc = tmp / "staging" / "Disc (2015)"
    (disc / "extras").mkdir(parents=True)
    def entry(name, ok, ep, guess):
        f = disc / "extras" / name
        f.write_bytes(b"x")
        return dict(file=str(f), target=str(tmp / "t" / name) if ok else None, confident=ok,
                    status="identified" if ok else "uncertain", episode=f"S01E{ep:02d}" if ok else None,
                    score=0.999 if ok else None, best_guess=guess, best_score=0.0, size=1,
                    calibration_id=None, imdb_episode=[1, ep] if ok else None, warnings=[], error=None)
    # the disc's own plan: E01, E02, E04 identified, one file unsure
    cache.save_mapping("watch", "Test Show", [entry("a.mkv", True, 1, "S01E01"),
                                              entry("b.mkv", True, 2, "S01E02"),
                                              entry("d.mkv", True, 4, "S01E04"),
                                              entry("c.mkv", False, 0, "S01E03")],
                       state_dir=state, source_dir=str(disc))
    # a later rerun of c.mkv: a ONE-file plan, still unsure
    cache.save_mapping("rerun", "Test Show", [entry("c.mkv", False, 0, "S01E03")],
                       state_dir=state, source_dir=str(disc))
    (row,) = overview(client)["uncertain"]               # the rerun supersedes the old entry
    assert row["likely"] == "episode" and row["disc"] == "Disc (2015)"


def test_edge_episodes_of_a_discs_run_count_as_likely_episodes(env, client):
    tmp, state, *_ = env
    pid, _ = make_plan(tmp, state, [("a.mkv", True, 0.999), ("b.mkv", True, 0.999),
                                    ("c.mkv", False, 0.0), ("d.mkv", False, 0.0)])
    plan = cache.load_mapping(pid, state)
    # identified E02 and E03 (positions 1-2); unsure files guess E01 (before) and E04 (after)
    for e, ep, guess in zip(plan["entries"], [2, 3, 0, 0], ["S01E02", "S01E03", "S01E01", "S01E04"]):
        e["imdb_episode"] = [1, ep] if e["confident"] else None
        e["best_guess"] = guess
    next((state / "plans").glob(f"*{pid}.json")).write_text(json.dumps(plan))
    assert [r["likely"] for r in overview(client)["uncertain"]] == ["episode", "episode"]


def test_watcher_shows_the_disc_it_is_identifying(env, client):
    _, state, ctx, _ = env
    ctx.events.write("disc_started", disc="/x/Mad Men (2007)")
    assert overview(client)["watcher"]["name"] == "Mad Men (2007)"
    ctx.events.write("disc_processed", disc="/x/Mad Men (2007)", show="Mad Men",
                     identified=3, total=4, moved=0)
    d = overview(client)
    assert d["watcher"] is None
    assert d["events"][0]["text"] == "identified Mad Men (2007): Mad Men, 3/4 files"


def staged(tmp, name, root="movies", n=1):
    d = tmp / "staging" / root / name
    d.mkdir(parents=True)
    for i in range(n):
        (d / f"f{i}.mkv").write_bytes(b"x")
    return d


def test_queue_sorts_folders_by_what_to_do_about_them(env, client):
    tmp, state, ctx, _ = env
    ctx.folders = [tmp / "staging" / "tv", tmp / "staging" / "movies"]
    unprocessed = staged(tmp, "Show (2020)", "tv", 2)
    import os
    for f in unprocessed.iterdir():                          # written long ago, never processed
        os.utime(f, (1_000_000, 1_000_000))
    staged(tmp, "Just-Finished (2024)", "tv", 1)   # written just now: ARM is done, watcher not yet
    film = staged(tmp, "Zoolander (2001)")
    unclear = staged(tmp, "Community Season 1 disc 2 (2009)")
    ready_disc = staged(tmp, "Mad Men (2007)", "tv", 2)
    old = staged(tmp, "Barbie-in-Rock-N-Royals (2015)_1", n=2)
    entries = [dict(file=str(ready_disc / "f0.mkv"), target=str(tmp / "shows" / "S01E01.mkv"),
                    confident=True, status="identified", episode="S01E01", score=0.999, size=1,
                    calibration_id=None, imdb_episode=[1, 1], warnings=[], error=None)]
    pid = cache.save_mapping("watch", "Mad Men", entries, state_dir=state, source_dir=str(ready_disc))
    # a disc already filed: an applied plan moved one file out of `old`, two others remain
    done = [dict(file=str(old / "gone.mkv"), target=str(tmp / "x.mkv"), confident=True, size=1)]
    oid = cache.save_mapping("watch", "30 Rock", done, state_dir=state, source_dir=str(old))
    plan = cache.load_mapping(oid, state)
    plan["applied"] = {"at": "t", "results": [{"file": str(old / "gone.mkv"), "target": "x",
                                               "renamed": True, "reason": ""}]}
    next((state / "plans").glob(f"*{oid}.json")).write_text(json.dumps(plan))
    (state / "state.json").write_text(json.dumps({
        str(film): {"outcome": "triage_movie"}, str(unclear): {"outcome": "triage_review"}}))
    d = overview(client)
    assert [(r["id"], r["folders"]) for r in d["ready"]] == [(pid, ["Mad Men (2007)"])]
    look = {r["name"]: r["why"] for r in d["look"]}
    assert set(look) == {"Show (2020)", "Community Season 1 disc 2 (2009)"}
    assert look["Show (2020)"] == "not processed yet"
    assert "could not tell movie from TV" in look["Community Season 1 disc 2 (2009)"]
    assert [r["name"] for r in d["busy"]] == ["Just-Finished (2024)"]
    assert [r["name"] for r in d["movies"]] == ["Zoolander (2001)"]
    assert [(r["name"], r["files"]) for r in d["leftovers"]] == [("Barbie-in-Rock-N-Royals (2015)_1", 2)]


def test_queue_keeps_arm_job_stages_apart(env, client):
    import sqlite3
    tmp, state, ctx, _ = env
    db = tmp / "arm.db"
    con = sqlite3.connect(db)
    con.execute("create table job (job_id integer, title text, label text, status text, "
                "no_of_titles integer, errors text, path text)")
    con.executemany("insert into job values (?,?,?,?,?,?,?)", [
        (1, "T", "Old_Disc", "success", 3, None, "/x/old"),
        (2, "T", "Mad_Men_Disc_4", "transcoding", 4, None, "/x/mm"),
        (3, "T", "Stranger_Than_Fiction", "transcoding", 4, None, "/x/stf"),
        (4, "T", "OITNB_Disc_1", "ripping", 4, None, "/x/oitnb"),
    ])
    con.commit()
    con.close()
    ctx.arm_db = db
    d = overview(client)
    stages = {j["name"]: j["stage"] for j in d["arm_active"]}
    assert stages == {"OITNB_Disc_1": "ripping", "Mad_Men_Disc_4": "transcoding",
                      "Stranger_Than_Fiction": "transcoding"}
    assert [(j["name"], j["status"]) for j in d["arm_done"]] == [("Old_Disc", "success")]
