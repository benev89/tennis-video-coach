# tennis-video-coach

Analyse my tennis strokes from iPhone video, on my own Windows PC, for free.
It finds **big** technique faults, backs every finding with a written evidence
rulebook, and hands a compact summary to my AI tennis coach in the Claude
project "Health & Fitness".

What it checks (23 checks, full table with evidence grades and camera views in [docs/evidence.md](docs/evidence.md)):

- **Serve, along the kinetic chain:** legs load, legs drive up, no freeze at the bottom, shoulder tilt,
  trunk rotation, tossing arm (reach and timing), arm extension at contact, contact in front, moving into the court.
- **Forehand / backhand:** unit turn, hip rotation, leg loading, falling back, late or jammed contact,
  free arm, blocked follow-through, rotation order (experimental).
- **Footwork in rallies:** split-step, adjustment steps, recovery.
- What it **can't** judge (grip, racket face, toss placement, ball stats) is listed there too.

- **No running costs:** MediaPipe pose tracking runs locally. No API keys, no cloud.
- **No fake precision:** it never says "elbow 87 instead of 90 degrees". Thresholds are far from
  "good", and a fault must show up in at least 60% of strokes. See [docs/evidence.md](docs/evidence.md).
- **The club coach owns technique:** each finding ends in a question for the coach, not a new technique.

Based on the NextWork "Build an AI Tennis Coach" project (MediaPipe + OpenCV,
stroke detection from hand-speed peaks), extended with serve and footwork
analysis, contact timing from the ball sound, an evidence rulebook, and no pro-clip comparison.

## 1. One-time setup on Windows

Open **PowerShell** (Start menu, type "PowerShell") and run these one by one.

Install `uv`, which installs Python and all packages for you:

```bash
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Install Git if you don't have it (`git --version` to check):

```bash
winget install --id Git.Git -e
```

Close PowerShell, open a new one, then get the code:

```bash
git clone https://github.com/benev89/tennis-video-coach.git
```

```bash
cd tennis-video-coach
```

```bash
uv sync
```

`uv sync` downloads Python 3.12 and the packages into this folder only (about 300 MB).
The free MediaPipe pose model (about 30 MB) downloads automatically on the first run.

## 2. Film (iPhone 16)

Short version (full guide with diagrams of camera positions: [docs/filming-guide.md](docs/filming-guide.md)):

| Clip | Camera | Setting | Run with |
| --- | --- | --- | --- |
| Serves (10 first + 10 second, separate clips) | **back** (default): 3-5 m behind your baseline, about 1.5 m high | Slo-mo 120 fps or video 1080p60 | `--stroke serve` |
| Forehands / backhands from a basket or feed | **back** | 1080p60 | (nothing extra) |
| Rally or match play | **back** | 1080p60 | `--context rally` |
| Once a month: serves and forehands | **side**: fence, level with you, hip height, 6-10 m away | 1080p60 | `--view side` |

The back view covers 19 of the 23 checks. The side view adds the 4 that need depth: serve contact
behind the body, moving into the court, leaning back, and late contact.

Phone in landscape, 1x lens (not 0.5x), whole body always in the picture, phone fixed (fence clamp/tripod).
Copy the videos to the PC with a USB cable (Windows "Photos" app: Import) or iCloud for Windows.

## 3. Analyse

Check the camera setup first (5 seconds, writes a skeleton video):

```bash
uv run tvc check "C:\Users\me\Pictures\IMG_1234.MOV"
```

Full analysis:

```bash
uv run tvc analyze "C:\Users\me\Pictures\IMG_1234.MOV" --label serve_1st --stroke serve
```

Output goes to `outputs\<date>_<label>\`:

- `report.md`: open in any editor or VS Code. Bottom line, big faults with evidence, numbers to track.
- `keyframes\*.jpg`: backswing / contact / finish with skeleton, one strip per finding.
- `annotated.mp4`: the clip with skeleton and stroke numbers. **Watch it once:** each number should sit on one real stroke.
- `summary.json`, `metrics.csv`, `landmarks.npz`: raw data.

To share an analysis for review or calibration without the video:

```bash
uv run tvc export outputs\2026-12-01_serve_1st --note "what I did on purpose"
```

This makes a small zip with landmarks, measurements, report and keyframes (no video, no sound).
How to film calibration clips and send them: [docs/validation-clips.md](docs/validation-clips.md).

The first run on a clip takes a few minutes (pose tracking on the CPU). The result is cached, so re-runs are fast.
`--model full` is about 2x faster and slightly less accurate.

### A whole session at once (recommended)

Put all clips of one session into a folder and give them names that say what they are, e.g.:

```
C:\Users\me\Tennis\2026-12-06\
    serve_1st.MOV        first serves
    serve_2nd.MOV        second serves
    forehand_basket.MOV  forehands from the basket
    rally.MOV            rally
    match_set1.MOV       match play
    serve_side.MOV       serves filmed from the side
```

```bash
uv run tvc session "C:\Users\me\Tennis\2026-12-06"
```

Every clip is analysed with settings taken from words in its name: `side`/`back`, `drill`/`rally`/`match`,
`serve`/`forehand` (`fh`)/`backhand` (`bh`), `1st`/`2nd`. Missing words fall back to the defaults (back view, drill,
automatic stroke type), so `IMG_1234.MOV` works too. Then it compares automatically:

- `1st` vs `2nd` serves: is the second serve a slower, shorter motion?
- a `match` clip vs a practice clip from the same camera position: does the swing shrink under pressure?

The result is `outputs\<date>_session_<folder>\session.md`: one table of all clips, the comparisons, and **one** block
for the AI coach covering the whole session. A clip that fails does not stop the others.

### Compare two clips by hand

Compare two analyses (e.g. before vs after a lesson):

```bash
uv run tvc compare outputs\2026-12-01_serve_1st outputs\2026-12-01_serve_2nd --out serve_1st_vs_2nd.md
```

## 4. Use it with my AI coach (Health & Fitness project)

Copy the block under **"For my AI coach"** at the end of `session.md` (or `report.md` for a single clip) into a chat in the
Health & Fitness project, and attach the keyframe images if useful. Setup (once) is in
[integration/README.md](integration/README.md).

## Options

| Option | Meaning |
| --- | --- |
| `--hand left` | for left-handers |
| `--view back/side` | where the camera was (default: back); decides which checks are allowed |
| `--context drill/rally/match` | rally/match enables footwork checks (back view only) |
| `--stroke serve/forehand/backhand` | force one stroke type for a single-stroke clip (default: automatic) |
| `--no-audio` | ignore the sound track (e.g. noisy hall with many courts) |
| `--slowmo-factor 4` | only if the file plays in slow motion on the PC (120 fps exported as 30 fps) |
| `--min-gap 1.5` | minimum seconds between strokes, raise it if one stroke gets two numbers |

## Troubleshooting

- **"Tracked the body in less than 90% of frames":** move the phone back, keep head and feet in frame, more light, nobody walking behind you.
- **A stroke gets two numbers / strokes are missing:** change `--min-gap`; for single-stroke clips use `--stroke`.
- **Serve labelled as forehand:** use `--stroke serve` for serve clips (recommended anyway).
- **Contact-point check says "needs ball sound":** the late-contact check only runs when the ball's impact sound gives exact timing. Indoors with many courts it can fail; that's intended, guessing would be worse.
- **Video plays in slow motion on the PC and `tvc check` reports about 30 fps:** add `--slowmo-factor 4` (120 fps) or `8` (240 fps).

## Development

```bash
uv run pytest
```

GitHub Actions runs the tests on **Windows and Linux** after every push (`.github/workflows/tests.yml`), including a
smoke test with the real MediaPipe model on an iPhone-style HEVC clip with sound (`TVC_SMOKE=1`).

The tests use a synthetic 3D player filmed by a virtual side and back camera. Each fault is
switched on individually and must be found in every view that can see it; good technique must
raise no alarm, also under heavy landmark noise.
Real-video validation is the job of the first clips (see docs/evidence.md, "Validation").
