#
# Copyright (c) 2026, deAPI Inc.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Turn the recording made by record_demo.py into demo/out/demo.mp4.

The picture is drawn from events.json: the waveform of the whole conversation with a playhead,
who is speaking, what the pipeline is doing, and the words as they were heard and said. The
sound is conversation.wav, unchanged. Needs Pillow, numpy and ffmpeg on PATH.

    python demo/render_video.py
"""

import json
import subprocess
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).parent / "out"
W, H, FPS = 1280, 720, 15
BG, PANEL, TEXT, MUTED = "#18181B", "#232327", "#FAFAFA", "#A1A1AA"
YELLOW, BLUE, RED, GREEN = "#FFBA00", "#7DD3FC", "#F87171", "#86EFAC"


def font(size: int, bold: bool = False):
    for name in ("segoeuib.ttf" if bold else "segoeui.ttf", "arialbd.ttf" if bold else "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def wrap(draw, text: str, fnt, width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if draw.textlength(trial, font=fnt) <= width:
            line = trial
        else:
            lines.append(line)
            line = word
    return lines + [line] if line else lines


def load():
    data = json.loads((OUT / "events.json").read_text(encoding="utf-8"))
    with wave.open(str(OUT / "conversation.wav")) as w:
        rate = w.getframerate()
        audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32)
    length = len(audio) / rate

    events = data["events"]
    users, heard, functions = [], [], []
    for e in events:
        if e["kind"] == "user":
            users.append({"start": e["t"], "end": None, "text": e["text"]})
        elif e["kind"] == "user_end":
            users[-1]["end"] = e["t"]
        elif e["kind"] == "heard":
            heard.append(e)
        elif e["kind"] == "function":
            functions.append(e)

    bots = []
    for chunk in data["bot_audio"]:
        if bots and chunk["t"] - bots[-1]["end"] < 0.5:
            bots[-1]["end"] = chunk["t"] + chunk["d"]
        else:
            bots.append({"start": chunk["t"], "end": chunk["t"] + chunk["d"], "words": []})
    # Each spoken sentence belongs to the reply that follows the user turn it answers.
    for e in events:
        if e["kind"] != "bot_word":
            continue
        after = [b for b in bots if b["end"] >= e["t"] - 0.5]
        (after[0] if after else bots[-1])["words"].append(e["text"])
    for b in bots:
        b["text"] = " ".join(b["words"])
        b["cut"] = any(
            u["start"] < b["end"] < u["start"] + 1.5 and u["start"] > b["start"] for u in users
        )
    return audio, rate, length, users, heard, functions, bots


def main():
    audio, rate, length, users, heard, functions, bots = load()
    f_title, f_sub, f_label, f_body, f_small = (
        font(40, True),
        font(20),
        font(22, True),
        font(28),
        font(18),
    )

    # Waveform strip: one column per pixel, coloured by who is speaking.
    wx0, wx1, wy, wh = 60, W - 60, 250, 70
    cols = wx1 - wx0
    per = len(audio) / cols
    peaks = np.array([np.abs(audio[int(i * per) : int((i + 1) * per)]).max() for i in range(cols)])
    peaks = peaks / max(peaks.max(), 1.0)

    def speaker_at(t: float) -> str | None:
        if any(u["start"] <= t <= u["end"] for u in users):
            return "user"
        if any(b["start"] <= t <= b["end"] for b in bots):
            return "bot"
        return None

    base = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(base)
    d.text((60, 44), "pipecat-deapi", font=f_title, fill=TEXT)
    d.text(
        (60, 100),
        "A Pipecat voice agent running on deAPI: speech-to-text, LLM and text-to-speech.",
        font=f_sub,
        fill=MUTED,
    )
    d.text(
        (60, 128),
        "Real-time recording of the live pipeline. Not cut, not sped up.",
        font=f_sub,
        fill=MUTED,
    )
    d.rounded_rectangle((wx0 - 16, wy - wh - 16, wx1 + 16, wy + wh + 16), 12, fill=PANEL)
    for i, p in enumerate(peaks):
        who = speaker_at(i * per / rate)
        colour = BLUE if who == "user" else YELLOW if who == "bot" else "#3F3F46"
        h = max(1, int(p * wh))
        d.line((wx0 + i, wy - h, wx0 + i, wy + h), fill=colour)
    d.rectangle((60, 356, 76, 372), fill=BLUE)
    d.text((86, 352), "User (scripted, voice by deAPI)", font=f_small, fill=MUTED)
    d.rectangle((400, 356, 416, 372), fill=YELLOW)
    d.text((426, 352), "Agent (deAPI voice)", font=f_small, fill=MUTED)

    frames = int(length * FPS)
    ffmpeg = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
            "-i", str(OUT / "conversation.wav"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-r", "30",
            "-c:a", "aac", "-b:a", "128k", "-shortest", str(OUT / "demo.mp4"),
        ],
        stdin=subprocess.PIPE,
    )  # fmt: skip

    for n in range(frames):
        t = n / FPS
        img = base.copy()
        d = ImageDraw.Draw(img)
        x = wx0 + int(t / length * cols)
        d.line((x, wy - wh - 10, x, wy + wh + 10), fill=TEXT, width=2)
        d.text((W - 60, 356), f"{t:4.1f} s", font=f_small, fill=MUTED, anchor="ra")

        # What the pipeline is doing right now.
        user = next((u for u in users if u["start"] <= t <= u["end"]), None)
        bot = next((b for b in bots if b["start"] <= t <= b["end"]), None)
        last_user = max(
            (u for u in users if u["start"] <= t), key=lambda u: u["start"], default=None
        )
        status, colour = "", MUTED
        if user and bot:
            status, colour = "User talks over the agent", RED
        elif user:
            status, colour = "User is speaking", BLUE
        elif bot:
            status, colour = "Agent is speaking  ·  DeAPITTSService", YELLOW
        elif last_user:
            said = next((h for h in heard if h["t"] >= last_user["end"]), None)
            next_bot = next((b for b in bots if b["start"] >= last_user["end"]), None)
            if said and t < said["t"]:
                status = "Transcribing  ·  DeAPISTTService"
            elif next_bot and t < next_bot["start"]:
                status = "Thinking and synthesizing speech  ·  DeAPILLMService, DeAPITTSService"
        cut = next((b for b in bots if b["cut"] and b["end"] <= t <= b["end"] + 2.5), None)
        if cut and not bot:
            status, colour = "Interrupted: the agent stopped mid-sentence", RED
        d.text((60, 404), status, font=f_label, fill=colour)

        # The conversation so far: the last user turn and the reply to it.
        y = 456
        if last_user:
            said = next((h for h in heard if last_user["end"] <= h["t"] <= t), None)
            d.text((60, y), "USER", font=f_label, fill=BLUE)
            text = said["text"] if said else "…"
            for line in wrap(d, text, f_body, W - 260):
                d.text((180, y - 4), line, font=f_body, fill=TEXT)
                y += 38
            if said:
                d.text((180, y), "transcript from DeAPISTTService", font=f_small, fill=MUTED)
            y += 40
            call = next((f for f in functions if last_user["end"] <= f["t"] <= t), None)
            if call:
                d.text((60, y), "TOOL", font=f_label, fill=GREEN)
                d.text((180, y), call["text"], font=f_small, fill=GREEN)
                y += 40
            reply = next((b for b in bots if last_user["end"] <= b["start"] <= t), None)
            if reply:
                d.text((60, y), "AGENT", font=f_label, fill=YELLOW)
                for line in wrap(d, reply["text"], f_body, W - 260)[:3]:
                    d.text((180, y - 4), line, font=f_body, fill=TEXT)
                    y += 38
        ffmpeg.stdin.write(img.tobytes())

    ffmpeg.stdin.close()
    ffmpeg.wait()
    print(OUT / "demo.mp4", f"{length:.1f} s")


if __name__ == "__main__":
    main()
