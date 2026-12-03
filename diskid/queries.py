"""Read-side views of diskid's durable state: plans, per-disc state, ARM jobs.

Everything here only *reads* (plus `plan_moves`, which inspects the filesystem).
It exists so the web UI -- and anything else that wants to answer "what's in
the queue?" -- doesn't re-derive it from files. Results are plain JSON-able data.

A *file id* names one entry of one plan: `<plan id>.<index>`, e.g. `5ee1cb8c.3`.
Plans are immutable once written, so an id keeps pointing at the same entry; a
rerun of a file makes a new plan and so a new id.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

from . import arm, cache

#: A folder written to this recently, with no result yet, is settling, not waiting for a person.
SETTLING_SECONDS = 15 * 60

#: How many of the newest plans `uncertain_files` looks through.
RECENT_PLANS = 60

_FILE_ID = re.compile(r"^([0-9a-f]{8})\.(\d+)$")


class LookupFailed(ValueError):
    """An id that doesn't name anything (message is written for the caller to read)."""


def file_id(plan_id: str, index: int) -> str:
    return f"{plan_id}.{index}"


def parse_file_id(text: str) -> tuple[str, int]:
    m = _FILE_ID.match(text.strip().removeprefix("file:"))
    if not m:
        raise LookupFailed(f"{text!r} is not a file id (expected like 5ee1cb8c.3)")
    return m[1], int(m[2])


def find_observation(calibration_log: Path | None, obs_id: str | None) -> dict | None:
    """The calibration `observation` record with this id (None if absent or unreadable)."""
    if not calibration_log or not obs_id:
        return None
    needle = f'"id": "{obs_id}"'
    found = None
    try:
        with calibration_log.open() as f:
            for line in f:
                if needle in line and '"observation"' in line:
                    found = json.loads(line)
    except (OSError, json.JSONDecodeError):
        return None
    return found


def _code(season: int, episode: int) -> str:
    return f"S{season:02d}E{episode:02d}"


def disc_dir_of(path: str | Path) -> Path:
    """The disc folder a ripped file belongs to. ARM puts every non-main title in an
    `extras/` subfolder whatever it contains, so that name says nothing about the file."""
    parent = Path(path).parent
    return parent.parent if parent.name.lower() == "extras" else parent


def disc_context(plans: list[dict]) -> dict[Path, dict[int, set[int]]]:
    """For each disc folder, the episodes (IMDb numbering) identified for it in ANY plan.

    Reruns write one-file plans with no neighbours, so a file's disc context has to
    come from every plan that touched the same disc, moved or not.
    """
    ctx: dict[Path, dict[int, set[int]]] = {}
    for plan in plans:
        for e in plan["entries"]:
            if e["confident"] and e.get("imdb_episode"):
                s_, ep = e["imdb_episode"]
                ctx.setdefault(disc_dir_of(e["file"]), {}).setdefault(s_, set()).add(ep)
    return ctx


def context_for(state_dir: Path) -> dict[Path, dict[int, set[int]]]:
    return disc_context([p for p in cache.list_plans(state_dir) if not p.get("discarded")])


def gap_hint(plan: dict, entry: dict, context: dict | None = None) -> str | None:
    """Does this unsure file's best guess fill a hole in the disc's identified episodes?

    Discs hold consecutive episodes, so a file that can't be matched but whose
    best guess is exactly a missing number is very likely that episode (the
    matcher's hallucination weakness makes such files fail unsure). Numbers are
    in IMDb numbering, as `best_guess` is.
    """
    guess = entry.get("best_guess")
    m = re.fullmatch(r"S(\d+)E(\d+)", guess or "")
    if not m or entry["confident"]:
        return None
    season, ep = int(m[1]), int(m[2])
    if context is None:
        context = disc_context([plan])
    have = sorted(context.get(disc_dir_of(entry["file"]), {}).get(season, ()))
    if not have:
        return None
    lo, hi = have[0], have[-1]
    missing = [n for n in range(lo, hi + 1) if n not in have]
    if ep in missing:
        return (f"fits a gap: this disc's other files cover {_code(season, lo)}-E{hi:02d} "
                f"except {', '.join(f'E{n:02d}' for n in missing)}, and the best guess is "
                f"E{ep:02d} - probably that episode")
    if ep in (lo - 1, hi + 1):
        side = "just before" if ep < lo else "just after"
        return (f"fits the disc's sequence: its other files cover {_code(season, lo)}-E{hi:02d} "
                f"and the best guess E{ep:02d} comes {side} that run (a disc's first or last "
                "episode) - probably that episode")
    return (f"does not fit a gap: the disc's other files cover {_code(season, lo)}-E{hi:02d}, "
            f"and {_code(season, ep)} is " + ("already taken by another file" if ep in have
                                           else "outside that range") + " - possibly an extra")


def file_detail(plan: dict, idx: int, entry: dict, obs: dict | None,
                context: dict | None = None) -> dict[str, Any]:
    """Everything known about one file's verdict: top matches, null probability, clips, gap hint."""
    out: dict[str, Any] = dict(
        id=file_id(plan["id"], idx), name=_name(entry), show=plan["show"],
        disc=disc_dir_of(entry["file"]).name, confident=entry["confident"],
        episode=entry.get("episode"), episode_title=entry.get("episode_title"),
        score=entry.get("score"), best_guess=entry.get("best_guess"),
        best_score=entry.get("best_score"),
        target=str(Path(*Path(entry["target"]).parts[-3:])) if entry.get("target") else None,
        error=entry.get("error"), warnings=entry.get("warnings") or [],
        on_disk=os.path.isfile(entry["file"]), plan=plan["id"], made=plan["created"],
        gap=gap_hint(plan, entry, context),
        duration=None, clips_used=None, ranked=[], null=None, clips=[])
    if obs:
        out.update(duration=obs.get("duration"), clips_used=obs.get("n_clips"),
                   null=obs.get("null"),
                   ranked=[dict(code=_code(s_, e_), p=p_) for s_, e_, p_ in obs.get("ranked", [])],
                   clips=[dict(t=c.get("t"), text=c.get("text", "").strip(),
                               leader=_code(*c["top"][:2]) if c.get("top") else None,
                               leader_p=c["top"][2] if c.get("top") else None,
                               null=c.get("null"))
                          for c in obs.get("clips", [])])
    return out


def get_plan(state_dir: Path, plan_id: str) -> dict:
    plan_id = plan_id.strip().removeprefix("plan:")
    plan = cache.load_mapping(plan_id, state_dir) if plan_id.isalnum() else None
    if plan is None:
        raise LookupFailed(f"no plan {plan_id!r} (see queue / unidentified)")
    return plan


def get_entry(state_dir: Path, fid: str) -> tuple[dict, int, dict]:
    plan_id, idx = parse_file_id(fid)
    plan = get_plan(state_dir, plan_id)
    if idx >= len(plan["entries"]):
        raise LookupFailed(f"plan {plan_id} has {len(plan['entries'])} files; no file {idx}")
    return plan, idx, plan["entries"][idx]


def _name(entry: dict) -> str:
    return Path(entry["file"]).name


def recent_plans(state_dir: Path, limit: int = RECENT_PLANS) -> list[dict]:
    """Newest `limit` plans, oldest first, skipping ones marked discarded."""
    plans = [p for p in cache.list_plans(state_dir) if not p.get("discarded")]
    return plans[-limit:]


def uncertain_files(state_dir: Path, limit: int = 20) -> list[dict]:
    """Files whose *latest* result is unsure and that still exist on disk.

    Newer plans supersede older ones for the same path, so a file that was
    rerun, identified and moved, or deleted drops off the list.
    """
    context = context_for(state_dir)
    latest: dict[str, tuple[dict, int, dict]] = {}
    for plan in recent_plans(state_dir):
        for i, e in enumerate(plan["entries"]):
            latest[e["file"]] = (plan, i, e)
    out = []
    for path, (plan, i, e) in latest.items():
        if e["confident"] or e.get("error") or not os.path.isfile(path):
            continue
        hint = gap_hint(plan, e, context)
        kind = (hint or "").split(":")[0]
        out.append(dict(id=file_id(plan["id"], i), name=_name(e), disc=disc_dir_of(path).name,
                        show=plan["show"], best_guess=e.get("best_guess"),
                        best_score=e.get("best_score"), made=plan["created"], hint=hint,
                        likely={"fits a gap": "episode", "fits the disc's sequence": "episode",
                                "does not fit a gap": "extra"}.get(kind)))
    out.sort(key=lambda r: r["made"], reverse=True)
    return out[:limit]


#: What the watcher's recorded outcomes mean, for a person reading the queue.
_OUTCOME_WORDS = {
    "triage_movie": "looks like a movie, not TV: left alone",
    "triage_review": "could not tell movie from TV: left alone, needs a look",
    "no_show": "could not work out which show this is",
}


def _disc_state(state: dict, folder: Path) -> dict:
    return state.get(str(folder), {})


def ready_plans(state_dir: Path, min_score: float, limit: int = 10,
                dirs: set[Path] | None = None) -> list[dict]:
    """Plans that have files which could be moved right now (newest first).

    Uses the same checks as `plan_moves`, so stale plans (sources gone, targets
    already there) never show up. Each carries its moves, problems and blocked
    files, plus the `signature` an apply must echo back. `dirs`, if given, collects
    the disc folders the moves come from.
    """
    out = []
    for plan in reversed(recent_plans(state_dir)):
        info = plan_moves(plan, min_score)
        if not (info["moves"] or info["blocked"]):
            continue
        by_src = {e["file"]: e for e in plan["entries"]}
        if dirs is not None:
            dirs.update(disc_dir_of(src) for src, _ in info["moves"])
        out.append(dict(
            id=plan["id"], show=plan["show"], made=plan["created"],
            folders=sorted({disc_dir_of(src).name for src, _ in info["moves"]}),
            moves=[dict(name=Path(src).name, episode=by_src[src].get("episode"),
                        title=by_src[src].get("episode_title"), score=by_src[src].get("score"),
                        target=str(Path(*Path(tgt).parts[-3:])))
                   for src, tgt in info["moves"]],
            problems=info["problems"], blocked=info["blocked"],
            unsure=sum(not e["confident"] for e in plan["entries"]),
            signature=info["signature"]))
        if len(out) >= limit:
            break
    return out


def _moved_from(state_dir: Path) -> dict[Path, int]:
    """Disc folder -> how many files any applied plan has already moved out of it."""
    moved: dict[Path, int] = {}
    for plan in cache.list_plans(state_dir):
        for r in (plan.get("applied") or {}).get("results", []):
            if r["renamed"]:
                d = disc_dir_of(r["file"])
                moved[d] = moved.get(d, 0) + 1
    return moved


#: ARM job statuses in words that can't be lumped together ("ripping" is only the first stage).
ARM_STAGES = {
    "ripping": "Ripping (disc in the drive)",
    "transcoding": "Transcoding (disc is out)",
    "info": "Reading the disc",
    "waiting": "Waiting to start",
}


def queue(state_dir: Path, folders: list[Path], arm_db: Path | None = None,
          min_score: float = 0.99) -> dict[str, Any]:
    """What needs attention, sorted by what to do about it.

    Staging folders are split into: ready to apply (shown under their plans),
    still being written by ARM or settling, left over from discs already filed
    (ignorable), movies (diskid doesn't file movies), and the few that need a
    person to look.
    """
    try:
        state = json.loads((state_dir / "state.json").read_text())
    except (OSError, json.JSONDecodeError):
        state = {}
    ready_folders: set[Path] = set()
    ready = ready_plans(state_dir, min_score, dirs=ready_folders)
    moved = _moved_from(state_dir)

    busy, leftovers, movies, look = [], [], [], []
    for root in folders:
        try:
            discs = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
        except OSError:
            continue
        for d in discs:
            try:
                mtimes = [f.stat().st_mtime for f in d.rglob("*") if f.is_file()]
            except OSError:
                mtimes = []
            n = len(mtimes)
            if n == 0:
                continue
            s = _disc_state(state, d)
            outcome = s.get("outcome")
            fresh = time.time() - max(mtimes) < SETTLING_SECONDS
            row = dict(name=d.name, root=root.name, files=n)
            if d in ready_folders:
                continue                                    # listed under ready
            if arm_db and arm.job_active(arm_db, d):
                busy.append({**row, "why": "ARM is still writing it"})
            elif moved.get(d):
                leftovers.append(row)
            elif fresh and not outcome:
                busy.append({**row, "why": "ARM just finished; the watcher picks it up shortly"})
            elif outcome == "triage_movie":
                movies.append(row)
            else:
                if outcome == "done":
                    why = (f"checked, {s.get('identified')} of {s.get('total')} files "
                           "identified, none ready")
                elif outcome in _OUTCOME_WORDS:
                    why = _OUTCOME_WORDS[outcome]
                else:
                    why = "not processed yet"
                look.append({**row, "why": why})

    jobs = arm.recent_jobs(arm_db, 8) if arm_db else []
    arm_active = [dict(id=j.get("job_id"), name=j.get("label") or j.get("title"),
                       stage=j["status"], stage_words=ARM_STAGES[j["status"]],
                       titles=j.get("no_of_titles"), started=j.get("start_time"))
                  for j in jobs if j.get("status") in ARM_STAGES]
    arm_done = [dict(id=j.get("job_id"), name=j.get("label") or j.get("title"),
                     status=j["status"], errors=j.get("errors"), stopped=j.get("stop_time"))
                for j in jobs if j.get("status") in arm.FINISHED][:3]
    return dict(arm_enabled=bool(arm_db), arm_active=arm_active, arm_done=arm_done,
                ready=ready, busy=busy, look=look, movies=movies, leftovers=leftovers)


#: Events that end a `disc_started`.
_DISC_FINISHED = ("disc_processed", "disc_no_show", "disc_error")

#: Events worth showing a person, in words.
_EVENT_WORDS = {
    "disc_started": "started identifying",
    "disc_processed": "identified",
    "disc_no_show": "no show found for",
    "disc_error": "error on",
    "disc_triaged": "triaged",
    "plan_applied": "applied plan",
    "ui_apply": "approved plan",
    "dirs_pruned": "cleaned up folders after plan",
}


def recent_events(state_dir: Path, n: int = 40, scan_bytes: int = 256 * 1024) -> list[dict]:
    """The newest `n` noteworthy events (newest first), read from the log's tail."""
    path = state_dir / "events.jsonl"
    try:
        with path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - scan_bytes))
            lines = f.read().decode(errors="replace").splitlines()[1 if size > scan_bytes else 0:]
    except OSError:
        return []
    out = []
    for line in lines:
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(ev, dict) and ev.get("event") in _EVENT_WORDS:
            out.append(ev)
    return out[::-1][:n]


def describe_event(ev: dict) -> str:
    """One event as a short line for a person."""
    kind = ev["event"]
    what = _EVENT_WORDS.get(kind, kind)
    if "disc" in ev:
        text = f"{what} {Path(ev['disc']).name}"
        if kind == "disc_processed":
            text += f": {ev.get('show') or '?'}, {ev.get('identified')}/{ev.get('total')} files"
            if ev.get("moved"):
                text += f", {ev['moved']} moved"
        elif kind == "disc_triaged":
            text += f" as {ev.get('verdict')}"
        elif kind in ("disc_error", "disc_no_show"):
            text += f": {ev.get('error') or ev.get('reason') or ''}"
        return text
    if kind in ("plan_applied", "ui_apply"):
        return f"{what} {ev.get('plan')}" + (f": {ev['moved']} moved" if "moved" in ev else "")
    if kind == "dirs_pruned":
        return f"{what} {ev.get('plan')}"
    return what


def watcher_busy(events: list[dict]) -> dict | None:
    """The disc the watcher is identifying now (name, since), if the newest disc event says so."""
    for ev in events:                       # newest first
        if ev["event"] == "disc_started":
            return dict(name=Path(ev["disc"]).name, since=ev.get("ts"))
        if ev["event"] in _DISC_FINISHED:
            return None
    return None


def plan_moves(plan: dict, min_score: float) -> dict[str, Any]:
    """What applying `plan` would do, checked against the disk right now.

    Returns `moves` (source, target), `problems` (reasons a file won't move; apply
    skips these safely), `blocked` (confident files scoring below `min_score`: an
    apply must refuse the whole plan while any exist), and `signature` -- a fingerprint of the moves, so
    an apply can insist on the exact set that was previewed.
    """
    moves, problems, blocked = [], [], []
    done = {r["file"] for r in (plan.get("applied") or {}).get("results", []) if r["renamed"]}
    for e in plan["entries"]:
        if not e["confident"] or e["file"] in done:
            continue
        src, tgt = e["file"], e.get("target")
        name = _name(e)
        if not tgt:
            problems.append(f"{name}: no target path")
        elif not os.path.isfile(src):
            problems.append(f"{name}: source file is gone")
        elif os.path.exists(tgt):
            problems.append(f"{name}: target already exists ({Path(tgt).name})")
        elif e.get("size") is not None and os.path.getsize(src) != e["size"]:
            problems.append(f"{name}: file changed since the plan was made")
        else:
            moves.append((src, tgt))
        if (e.get("score") or 0) < min_score:
            blocked.append(f"{name}: score {e.get('score') or 0:.3f} is below {min_score}")
    return {"moves": moves, "problems": problems, "blocked": blocked,
            "signature": json.dumps([plan["id"], moves], sort_keys=True)}
