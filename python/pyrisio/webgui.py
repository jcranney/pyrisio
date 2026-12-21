#!/usr/bin/env python
from typing import Optional
from werkzeug.exceptions import HTTPException
from flask import Flask, redirect, render_template, Response, request
from pyrisio.pyrisio import Keyword
from pyrisio.util import Shm
import time
import subprocess
import argparse

app = Flask(__name__)


@app.route("/")
def home():
    p = subprocess.Popen(
        ["ls", "/dev/shm"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    output, err = p.communicate()
    rc = p.returncode
    if rc != 0:
        print(err)
        raise RuntimeError(err)
    p = subprocess.Popen(
        ["sed", "-n", r"/.*\.im\.shm$/s/\.im\.shm$//p"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    output, err = p.communicate(input=output)
    rc = p.returncode
    if rc != 0:
        print(err)
        raise RuntimeError(err)

    shm_names = output.decode().splitlines()

    return render_template("home.html", shm_ims=map(Shm, shm_names))


@app.route("/shm/<shm_name>")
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


def gen(shm: Shm, dt: float = 0.1):
    """Generator to produce up-to-date frames, whenever a frame with a new
    cnt0 is available."""

    # just grab the current frame the first time through.
    frame = shm.to_png()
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
            frame = shm.to_png()
            old_cnt0 = shm.shm.get_cnt0()
            t0 = time.time()
            yield (FRAME_PREFIX + frame + FRAME_SUFFIX)
            continue

        # no new image and enough time passed, sleep a little and then
        # check again.
        time.sleep(dt / 2)


@app.route("/shm/<shm_name>/video_feed")
def video_feed(shm_name: str):
    return Response(
        gen(Shm(shm_name)), mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/shm/<shm_name>/update-kw", methods=["POST"])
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
    return redirect(f"/shm/{shm_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        "webgui",
        description="""developer's toolbox for viewing ISIO shm image streams over
a web interface.
""",
    )
    parser.add_argument(
        "--host",
        type=str,
        help="hostname to listen on. Defaults to 0.0.0.0",
        default="0.0.0.0",
    )
    parser.add_argument(
        "--port", type=int, help="port to listen on. Defaults to 7474", default=7474
    )
    parser.add_argument(
        "--debug",
        action="count",
        help="run flask in debug mode. Default off.",
        default=False,
    )
    args = parser.parse_args()
    app.run(host=args.host, port=args.port, debug=args.debug)
