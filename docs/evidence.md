# How this tool avoids BS

Three ways a video coach produces BS, and what this project does about each.

## 1. Fake precision

A single phone camera plus MediaPipe gives joint angles that are off by roughly
10 degrees or more, worse for rotations and anything pointing towards the camera.
Studies comparing MediaPipe with marker-based motion capture find it usable for
in-plane angles and trends, and weak for out-of-plane movement and small joint motions.

So:

- **Only big faults.** Each threshold sits far from typical good technique.
  Example: the serve leg-loading fault needs *both* less than 20 degrees of knee bend *and*
  hips barely lower than standing (under 5%). That means barely bending, not "bend 5 degrees more".
- **Patterns, not single strokes.** A fault is reported only if it appears in at
  least 60% of at least 4 well-tracked strokes.
- **Robust statistics.** Leg and rotation angles are smoothed, and ranges and maxima use
  percentiles, so a few jittery frames cannot create or hide a fault.
- **Timing-sensitive checks need exact timing.** Contact-point checks run only
  when the ball's impact sound pins down the moment of contact. A 50 ms error
  equals about one torso length of hand travel.
- **View-aware.** Each rule lists the camera views that can see it. Everything else is
  reported as "not checked", never guessed. Where a view sees something better, the tool
  measures it differently: rotation from behind uses the change of shoulder/hip width in the
  image, from the side it uses MediaPipe's 3D estimate.
- **Experimental checks are separate.** They are shown as "signals", never chosen as the priority,
  until real clips confirm them.
- **No pro-clip comparison.** Different camera, lens and speed make such comparisons
  mostly noise. Instead, compare yourself with yourself (`tvc compare`).

## 2. Made-up "evidence"

Every rule in [`evidence/faults.yaml`](../evidence/faults.yaml) has an evidence grade and sources:

| Grade | Meaning |
| --- | --- |
| A | Lab biomechanics links it to performance or load |
| B | Skilled players clearly differ, or the mechanism is well described |
| C | Coaching consensus with a plausible mechanism, little direct research |

The priority is chosen by grade first and how often the fault occurs second.

### What is checked, and from which camera view

The serve is followed along its kinetic chain (Kovacs & Ellenbecker's stages): legs load,
legs drive, rhythm, trunk tilt and rotation, tossing arm, hitting arm, contact, landing.
Leg use is more than knee bend: it is checked as **loading** (knees and hip lowering),
**rhythm** (no long freeze at the bottom) and **drive** (hips pushed up into the ball).

| Check | Grade | Side | Back | Notes |
| --- | :-: | :-: | :-: | --- |
| Serve: legs don't load (barely bend) | A | yes | yes |  |
| Serve: legs don't drive up into the ball | A | yes | yes |  |
| Serve: long pause at the bottom of the knee bend | B | yes | yes |  |
| Serve: shoulders stay level (no shoulder-over-shoulder tilt) | B | - | yes |  |
| Serve: trunk hardly rotates | B | yes | yes |  |
| Serve: tossing arm does not reach up | C | yes | yes |  |
| Serve: tossing arm drops early | C | yes | yes |  |
| Serve: hitting arm clearly bent at contact (low contact) | B | yes | yes |  |
| Serve: contact behind the body (toss too far back) | C | yes | - |  |
| Serve: body doesn't move into the court | C | yes | - |  |
| Serve: elbow far below shoulder height in the racket drop | C | yes | yes | experimental |
| Shoulders hardly turn (arm-only swing) | B | yes | yes |  |
| Hips hardly rotate | B | yes | yes |  |
| Legs stay straight (no loading) | B | yes | yes |  |
| Leaning back / falling away at contact | C | yes | - |  |
| Contact late (beside or behind the body) | C | yes | - | needs ball sound |
| Jammed: contact too close to the body | C | - | yes | needs ball sound |
| Free (left) arm not used in the forehand | C | yes | yes |  |
| Swing stops at contact (blocked follow-through) | C | yes | yes |  |
| Shoulders rotate before the hips (chain out of order) | B | yes | yes | experimental |
| No split-step before the shot | A | - | yes | rally/match only |
| Feet planted before the shot (few adjustment steps) | C | - | yes | rally/match only |
| No recovery after the shot | C | - | yes | rally/match only |

**Back view (your main setup): 19 of 23 checks.** It cannot see forward/back depth: serve contact
behind the body, landing into the court, leaning back, and late contact need the side view.
A 10-minute side-view clip once a month covers those.

### What this tool cannot judge (and won't pretend to)

| Not measurable from one phone video | Why |
| --- | --- |
| Grip, racket face angle, wrist lag, pronation, racket drop depth | The racket is not tracked; hands are only one landmark |
| Toss placement and height | Needs ball tracking (possible future addition) |
| Ball speed, spin, depth, placement, in/out | Needs ball tracking; that's SwingVision's job |
| Timing of the unit turn relative to the opponent's shot | Tried and removed: after an open finish, recovery and the next unit turn rotate the same way, so "start of the turn" is ill-defined without the ball |
| Volleys, overheads, slice quality | Not modelled yet (slices are recognised as backhands but not judged on slice technique) |
| Shot selection, tactics, mental state | Not visible in body landmarks; that's the journal's job |
| Injury risk | Not a medical tool |

### Honest caveats on the sources

- Most tennis biomechanics studies small groups of elite or advanced players. The
  "what to change" direction is plausible for club players but rarely tested on them.
  The Sensors 2021 knee-flexion paper is an exception: it studied intermediate players.
- **Thresholds are this project's own conservative choices,** not values taken from
  the papers. They are written in one file so they can be challenged and changed with a reason.
- Grade-C findings are the weakest. Treat them as "ask the coach", not as facts.

Sources (full list with notes in `faults.yaml`):

- Elliott, Fleisig, Nicholls, Escamilla (2003), J Sci Med Sport 6:76-87: knee flexion and shoulder load in the serve.
- Elliott (2006), Br J Sports Med 40:392-396: review; kinetic chain, stretch-shortening cycle, short pause at maximum knee flexion.
- Girard, Micallef, Millet (2005), Med Sci Sports Exerc 37:1021-1029: leg drive and skill level in the serve.
- Girard, Micallef, Millet (2007), J Strength Cond Res 21:950-957: restricting the knees lowers serve speed.
- Sensors 21:5254 (2021): knee flexion and serve performance in intermediate players.
- Bahamonde (2000), J Sports Sci 18:579-592: angular momentum from trunk tilt and rotation in the serve.
- Kovacs & Ellenbecker (2011), Sports Health 3:504-513: 8-stage serve model.
- Landlinger et al. (2010), J Sports Sci Med 9:643-651: pelvis and trunk rotation timing in the forehand.
- Genevois, Reid, Rogowski, Crespo (2015), J Sports Sci Med 14:194-202: backhand review.
- Uzu, Shinya, Oda (2009), J Sports Sci 27:1233-1240: split-step speeds up the first step.
- Elliott, Reid, Crespo (2003), Biomechanics of Advanced Tennis, ITF.

## 3. The AI coach inventing things

The AI coach in the Health & Fitness project only receives the summary block. It must:

- interpret only the listed findings, not invent new technique faults from numbers;
- link findings to the club coach's own cues, never contradict them;
- say "the video can't show that" for anything outside the rulebook.

The instructions for this are in [`integration/tennis-coach-video-mode.md`](../integration/tennis-coach-video-mode.md).

## Validation

**Done (automated tests, `uv run pytest`, 84 tests):**

- A synthetic 3D player with known good technique and **each fault switched on individually**,
  filmed by a virtual side and back camera.
- Every fault is found when injected alone, in every view that can see it. Some faults drag along a
  physically linked one, as in real life: leaning back also makes contact late; a toss behind also
  bends the arm; an arm-only swing also turns the hips less.
- Faults a view cannot see are listed as "not checked", never guessed.
- **Good technique raises no alarm, in both views, even under heavy landmark noise**
  (temporally correlated; 2 cm sideways and 6 cm in depth in 3D, 0.8 cm in the image).
- Under moderate noise every non-experimental fault is still found.
  Under heavy noise these are **missed**: straight legs (serve and groundstrokes), the long pause
  in the serve, and partly the split-step. Misses are the intended failure direction.
- 6 good + 2 bad strokes in one clip: no fault reported.

**Still to do with real clips** (see [validation-clips.md](validation-clips.md)):

1. A calibration session with deliberate faults, so each check is tested against a known answer.
2. Show the keyframe strips to the club coach once. Any disagreement is a reason to fix a threshold
   or drop a rule.
3. Outcome check over 6-8 weeks: do the journal numbers (free points on serve, double faults) move
   when a flagged fault goes away? If not, the fault was not the bottleneck.

## Adding or changing a rule

1. Write down the fault, why it matters, and the source with an honest grade.
2. Use a metric the camera view can actually see.
3. Set the threshold far from good technique.
4. Add the fault to the synthetic player (`tests/synth.py`) and check: injected alone it is found, good technique
   raises nothing, heavy noise causes no false alarm. Until a real calibration clip confirms it, mark it `experimental: true`.
