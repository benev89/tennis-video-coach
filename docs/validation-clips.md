# Validation clips: what to film and how to send it

The most valuable data for improving this tool is **your own footage**, filmed with your phone,
from your camera positions, at your level. Downloaded pro videos help very little (see the end).

The idea: you perform each fault **on purpose** in some reps and normally in others. Then we know
the right answer for every stroke and can check whether the tool finds it, misses it, or invents one.

## What you need

- Phone on a fence clamp or tripod (see [filming-guide.md](filming-guide.md)).
- About 45 minutes on court with a ball basket. A partner for the rally part (15 minutes).
- Keep a note of what you did in each clip (the phone's notes app is fine).

## Shot list

Each clip: 8 normal reps, then 8 reps with the fault exaggerated. Say "normal" and "fault" out loud
before each block, which makes it easy to check later. **One clip per line, camera fixed during the clip.**

### Camera behind you (3-5 m behind the baseline, about 1.5 m high)

| # | Clip | Fault reps: exaggerate this |
| --- | --- | --- |
| B1 | Serves | legs straight, no knee bend |
| B2 | Serves | bend, but stay down: no push up into the ball |
| B3 | Serves | freeze 1-2 s at the bottom of the knee bend |
| B4 | Serves | keep the shoulders level (no shoulder-over-shoulder) |
| B5 | Serves | tossing arm drops right after the release |
| B6 | Serves | hit with a clearly bent arm (low contact) |
| B7 | Forehands from the basket | arm-only swing, no shoulder turn |
| B8 | Forehands from the basket | left arm hanging, not used |
| B9 | Forehands from the basket | stop the racket at contact |
| B10 | Forehands from the basket | stand too close to the ball (jammed) |
| B11 | Backhands from the basket | arm-only swing |
| B12 | Rally (3 min) | first half normal; second half: no split-step and no recovery |

### Camera at the side fence (level with you, hip height, 6-10 m away)

| # | Clip | Fault reps: exaggerate this |
| --- | --- | --- |
| S1 | Serves | toss behind your head |
| S2 | Serves | land behind the baseline, no forward drive |
| S3 | Forehands from the basket | late contact (let the ball come beside the body) |
| S4 | Forehands from the basket | lean back at contact |

That's 16 clips, about 2-3 minutes each. If you only have time for some, do B1, B2, B7, B9 and B12 first.

## How to process and send them

On your PC, for each clip (example for B1):

```bash
uv run tvc analyze "C:\path\to\IMG_0101.MOV" --label B1_serve_no_knee --view back --stroke serve
```

```bash
uv run tvc export outputs\2026-12-06_B1_serve_no_knee --note "reps 1-8 normal, reps 9-16 straight legs"
```

The export makes a small `.zip` (typically 1-5 MB) next to the output folder with:
body landmarks (numbers only), measurements, the report and the keyframe images.
**No video and no sound.** Add `--no-images` if you don't want to share the keyframe pictures.

Then send the zips one of two ways:

1. **Easiest:** start a Claude Code session on this repository and attach the zip files to your message
   (paperclip or drag and drop). Say "validation clips, please calibrate".
2. **Or commit them:** put the zips into a folder `validation/` in the repository on a new branch and push it.
   Then ask Claude to use that branch.

With the landmarks I can re-run every check, tune thresholds and stroke detection, and turn experimental checks
into normal ones (or drop them) without needing the videos.

## Should you download videos from the internet?

**No, not as a first step.**

- **Pro videos (YouTube etc.)**: broadcast cameras are high, moving and zoomed, unlike your phone. They also
  show near-perfect technique, so they can't test whether a fault is detected. Downloading them is also
  against YouTube's terms of service. Not useful enough to justify it.
- **Public research datasets**: the best-known one, THETIS (Gourgari et al., 2013), has 1,980 clips of
  55 players performing 12 tennis strokes, filmed indoors with a Kinect. The players **swing without a ball**,
  so there's no impact sound, and the camera is not in either of your positions. It could help later to test
  stroke classification across many players, but not the fault checks. Skip it for now.
- **Claude computer use for downloading:** not needed; nothing on the internet is worth it at this stage.

Your 16 clips with known faults are worth more than hundreds of downloaded videos.
