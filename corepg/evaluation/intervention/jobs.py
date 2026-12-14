"""Build isolated, single-version requests. No reference fields are read here."""
from pathlib import Path

from corepg.files import read
from .dvic_protocol import make_messages, sha


def jobs_for(row):
    cfg = read(Path(__file__).resolve().parents[2] / "prompts" / "independent.json")
    sid = row["sample_id"]
    jobs = {}
    for version in ("before", "after"):
        source = row["source_" + version]
        for view in ("prg", "org"):
            uid = f"{sid}:{version}:{view}"
            jobs[uid] = dict(job_id=uid, sample_id=sid, version=version, view=view,
                             source_sha256=sha(source), messages=make_messages(source, view, cfg))
    return jobs
