# How this tool avoids BS

Three ways a video coach produces BS, and what this project does about each.

## 1. Fake precision

A single phone camera plus MediaPipe gives joint angles that are off by roughly
10 degrees or more, worse for rotations and anything pointing towards the camera.
Studies comparing MediaPipe with marker-based motion capture find it usable for
sagittal-plane (side-view) angles and trends, and weak for out-of-plane movement
and small joint motions.

So:

- **Only big faults.** Each threshold sits far from typical good technique.
  Example: the serve leg-drive fault fires below 20 degrees of knee bend. That
  means barely bending, not "bend 5 degrees more".
- **Patterns, not single strokes.** A fault is reported only if it appears in at
  least 60% of at least 4 well-tracked strokes.
- **Robust statistics.** Leg and rotation angles are smoothed, and ranges and maxima use
  percentiles, so a few jittery frames cannot create or hide a fault.
- **Timing-sensitive checks need exact timing.** The contact-point check runs only
  when the ball's impact sound pins down the moment of contact. A 50 ms error
  equals about one torso length of hand travel.
- **View-aware.** Each rule lists the camera views that can see it. Everything else is
  reported as "not checked", never guessed.
- **No pro-clip comparison.** Different camera, lens and speed make such comparisons
  mostly noise. Instead, compare yourself with yourself (`tvc compare`).

## 2. Made-up "evidence"

Every rule in [`evidence/faults.yaml`](../evidence/faults.yaml) has an evidence grade and sources:

| Grade | Meaning | Rules |
| --- | --- | --- |
| A | Lab biomechanics links it to performance or load | serve leg drive, split-step |
| B | Skilled players clearly differ, or the mechanism is well described | serve contact height, unit turn, hip rotation, leg loading |
| C | Coaching consensus with a plausible mechanism, little direct research | tossing arm, free arm, late contact, blocked follow-through, planted feet |

The report shows the grade next to each finding, and the priority is chosen by
grade first and how often the fault occurs second. Honest caveats on the sources:

- Most tennis biomechanics studies small groups of elite or advanced players. The
  "what to change" direction is plausible for club players but rarely tested on them.
  The Sensors 2021 knee-flexion paper is an exception: it studied intermediate players.
- **Thresholds are this project's own conservative choices,** not values taken from
  the papers. They are written in one file so they can be challenged and changed
  with a reason.
- Grade-C findings are the weakest. Treat them as "ask the coach", not as facts.

Sources (full list in `faults.yaml`):

- Elliott, Fleisig, Nicholls, Escamilla (2003), J Sci Med Sport 6:76-87: knee flexion and shoulder load in the serve.
- Girard, Micallef, Millet (2005), Med Sci Sports Exerc 37:1021-1029: leg drive and skill level in the serve.
- Girard, Micallef, Millet (2007), J Strength Cond Res 21:950-957: restricting the knees lowers serve speed.
- Kovacs & Ellenbecker (2011), Sports Health 3:504-513: 8-stage serve model.
- Landlinger et al. (2010), J Sports Sci Med 9:643-651: pelvis and trunk rotation in the forehand.
- Genevois, Reid, Rogowski, Crespo (2015), J Sports Sci Med 14:194-202: backhand review (two-handed backhand relies on trunk rotation).
- Uzu, Shinya, Oda (2009), J Sports Sci 27:1233-1240: split-step speeds up the first step.
- Elliott, Reid, Crespo (2003), Biomechanics of Advanced Tennis, ITF.

## 3. The AI coach inventing things

The AI coach in the Health & Fitness project only receives the summary block. It must:

- interpret only the listed findings, not invent new technique faults from numbers;
- link findings to the club coach's own cues, never contradict them;
- say "the video can't show that" for anything outside the rulebook.

The instructions for this are in [`integration/tennis-coach-video-mode.md`](../integration/tennis-coach-video-mode.md).

## Validation

**Done (automated tests, `uv run pytest`):**

- A synthetic 3D player with known good and bad technique, for forehand, two-handed backhand,
  serve and back-view footwork.
- Good technique: no false alarms, also under realistic landmark noise
  (temporally correlated, 1-2 cm sideways and 3-6 cm in depth).
- Bad technique: all built-in faults found under moderate noise.
  Under heavy noise, the knee-bend faults can be **missed**. Misses are the intended failure
  direction: better no finding than an invented one.
- 6 good + 2 bad strokes in one clip: no fault reported, because one bad swing is not a pattern.

**Still to do with real clips:**

1. First real clip: check `annotated.mp4` frame by frame. Are the stroke numbers on the right
   strokes? Is the "contact" label at the hit?
2. Show the keyframe strips to the club coach once. Does the coach agree with what the tool
   flags and what it does not flag? Any disagreement is a reason to fix a threshold or drop a rule.
3. Outcome check over 6-8 weeks: do the journal numbers (free points on serve, double
   faults) move when a flagged fault goes away? If not, the fault was not the bottleneck.

## Adding or changing a rule

1. Write down the fault, why it matters, and the source with an honest grade.
2. Use a metric the camera view can actually see. Prefer side-view, in-plane measurements.
3. Set the threshold far from good technique, then add a synthetic test for good (no alarm) and bad (alarm).
