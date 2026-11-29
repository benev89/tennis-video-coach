# Filming guide (iPhone 16)

Good footage matters more than any code improvement. Ten minutes of careful setup
saves a useless analysis.

## iPhone settings (once)

- **Settings > Camera > Record Video:** 1080p at 60 fps. (4K is not needed and makes analysis slower.)
- **Settings > Camera > Record Slo-mo:** 1080p at 120 fps. Use this for serves outdoors or in a bright hall.
  240 fps gets dark and flickers under hall lighting.
- **Settings > Camera > Formats:** "High Efficiency" is fine; the tool converts HEVC automatically.
- Use the **1x** lens, never 0.5x (wide-angle distortion bends the body).
- Tap and hold on yourself to lock focus and exposure (AE/AF lock).

## Camera positions

```
                        NET
   ===================================================
   |                       |                         |
   |                       |                         |
   |                       |                         |
   |-----------------------+-------------------------|
   |                                                 |
   |                    YOU (X)                      |
   ===================================================  baseline
 [S]  <- SIDE view: at the side fence, level with you,          
          looking along the baseline, 6-10 m away, hip height (about 1 m)

                       [B]  <- BACK view: 3-5 m behind the baseline, centred,
                               about 1.5 m high (fence clamp)
```

**Back view (default, your main setup)** sees left/right and up/down: leg loading and drive,
shoulder tilt and rotation (from the change of shoulder width), tossing arm, arm extension,
spacing to the ball, split-step, adjustment and recovery steps. 19 of the 23 checks.

**Side view** sees forward/back and up/down: serve contact in front, moving into the court,
leaning back, late contact. Film it about once a month for those 4 checks.

## Checklist before you press record

1. Phone fixed (fence clamp or tripod), landscape, does not move during the clip.
2. **Whole body visible at all times,** including the racket arm overhead on the serve and feet on the split-step. Leave a margin.
3. You are the biggest person in the picture. Others walking through the frame can confuse the tracker.
4. Clothing that contrasts with the background (no dark green shirt against a dark green fence).
5. Run `tvc check` on the first test clip: tracking should be 90% or more.

## Clips that give the most useful answers

| Clip | What it answers |
| --- | --- |
| 10 first serves + 10 second serves, back view, **separate clips** | Leg drive, contact height, tossing arm. `tvc compare` shows whether the second serve is a slower, shorter motion (the "soft second serve" question). |
| 15 forehands + 15 backhands from a basket, back view | Unit turn, hip rotation, legs, free arm, spacing to the ball, follow-through. |
| 3-5 min rally, back view | Split-step and footwork. |
| Practice set or the "8-2 simulator", back view | Does the swing shorten when leading? Compare with a neutral rally using `tvc compare`. |

Keep each clip to one camera position. Start and stop recording rather than moving the phone during a clip.

For calibration clips with deliberate faults (to test and improve the tool), see [validation-clips.md](validation-clips.md).
