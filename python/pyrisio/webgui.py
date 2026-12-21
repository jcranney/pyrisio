#!/usr/bin/env python
from dataclasses import dataclass
from typing import Optional, Sequence
from werkzeug.exceptions import HTTPException
from flask import Flask, redirect, render_template, Response, request
from pyrisio.pyrisio import Keyword
from pyrisio.util import Shm
from PIL import Image
import time
import subprocess

app = Flask(__name__)


def get_frame(shm: Shm) -> bytes:
    """Returns the latest frame in jpeg format"""
    array = shm.read()
    out = Image.fromarray(array)._repr_png_()
    assert type(out) is bytes
    return out


@app.route("/")
def home():
    p = subprocess.Popen(
        ["shmimfo", "-b", "--freq", "-p", "0.1"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    output, err = p.communicate()
    rc = p.returncode
    if rc != 0:
        print(err)
        raise RuntimeError(err)
    table = [[y.decode() for y in x.split()] for x in output.splitlines()]

    return render_template("home.html", table=table)


@app.route("/<shm_name>")
def shm_channel(shm_name: str):
    shm = Shm(shm_name)
    return render_template(
        "channel.html",
        shm_name=shm_name,
        keywords=shm.shm.get_all_keywords(),
        shape=shm.shape,
        dtype=shm.dtype,
    )


FRAME_PREFIX = b"--frame\r\n" b"Content-Type: image/png\r\n\r\n"
FRAME_SUFFIX = b"\r\n"


def gen(shm: Shm, sem_idx: Optional[int] = 0, dt: float = 0.1):
    """Generator to produce up-to-date frames, whenever a frame with a new
    cnt0 is available."""

    # just grab the current frame the first time through.
    frame = get_frame(shm=shm)
    old_cnt0 = shm.shm.get_cnt0()
    t0 = time.time()
    yield (FRAME_PREFIX + frame + FRAME_SUFFIX)

    while True:
        # check that enough time has passed
        if time.time() < t0 + dt:
            # not enough time passed, continue
            continue

        # enough time passed, check for new image
        if shm.shm.get_cnt0() != old_cnt0:
            # different frame available, yield it
            frame = get_frame(shm=shm)
            old_cnt0 = shm.shm.get_cnt0()
            t0 = time.time()
            yield (FRAME_PREFIX + frame + FRAME_SUFFIX)
            continue

        # no new image and enough time passed, sleep a little and then
        # check again.
        time.sleep(dt / 2)


@app.route("/<shm_name>/video_feed")
def video_feed(shm_name: str):
    return Response(
        gen(Shm(shm_name)), mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/<shm_name>/update-kw", methods=["POST"])
def update_keyword(shm_name: str):
    shm = Shm(shm_name)
    idx = request.form.get("idx")
    if idx is None or not idx.isdigit():
        raise HTTPException(f"invalid keyword index: {idx}")
    name = request.form.get("name", "")
    if len(name) > 16:
        l = len(name)
        raise HTTPException(f"Name is too long, maximum 16 chars (currently {l})")
    type = request.form.get("type", "")
    value = request.form.get("value", "")
    comment = request.form.get("comment", "")
    if len(comment) > 80:
        l = len(comment)
        raise HTTPException(f"Comment too long, maximum 80 characters (currently {l})")
    match type:
        case "unused":
            kw = Keyword.new_unused(name=name, comment=comment)
        case "long":
            try:
                kw = Keyword.new_i64(name=name, comment=comment, val=int(value))
            except ValueError as e:
                raise HTTPException(f"{e}")
        case "double":
            try:
                kw = Keyword.new_f64(name=name, comment=comment, val=float(value))
            except ValueError as e:
                raise HTTPException(f"{e}")
        case "16-char string":
            kw = Keyword.new_str(name=name, comment=comment, val=value)
        case type:
            raise HTTPException(f"Bad request! Keyword type unsupported: {type}")
    shm.set_keyword(int(idx), kw)
    print(shm.get_keyword(int(idx)).get_name())
    return redirect(f"/{shm_name}")


if __name__ == "__main__":
    app.run(host="0.0.0.0", debug=True)
