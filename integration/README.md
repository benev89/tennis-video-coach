# Connecting the video coach to the Health & Fitness project

The analysis runs on the PC; the coaching happens in the Claude project. Nothing
syncs automatically (no script can write into a claude.ai project), so the link is
a copy-paste of one block. That's deliberate: it keeps it free and keeps the AI
coach working from measured findings only.

## One-time setup (about 10 minutes)

1. **Add a project doc "Tennis – Video log"** with the content of
   [`tennis-video-log.md`](tennis-video-log.md). The coach keeps it, the same way as the match journal.
2. **Add the rulebook to the project knowledge:** upload [`../evidence/faults.yaml`](../evidence/faults.yaml).
   Then the coach knows exactly which faults the tool can and cannot detect, plus their evidence grades.
3. **Add the video mode to the tennis-coach skill.** In claude.ai open the tennis-coach skill
   (or ask Claude with the skill-creator in a chat: "add this mode to my tennis-coach skill") and add
   the section from [`tennis-coach-video-mode.md`](tennis-coach-video-mode.md).

## After each analysis

1. Open `outputs\<date>_<label>\report.md`.
2. Copy the block under **"For my AI coach"** into a new chat in Health & Fitness.
   Optionally attach 1-2 keyframe images and the `compare` result.
3. The coach logs it in the video log, links the priority to your coach's cues and journal, and gives
   one tool and one drill. If a finding has a gym link, it becomes a note for the Sunday weekly fitness plan.

## What flows where

```
iPhone clip ──> tvc analyze (PC, free) ──> report.md
                                             │  "For my AI coach" block
                                             v
                     Health & Fitness project: tennis-coach skill (video mode)
                       ├─ Tennis – Video log           (new entry)
                       ├─ Tennis – Coach cues          (finding -> cue / question for the coach)
                       ├─ Tennis – Match journal       (pattern check: practice vs pressure)
                       └─ weekly-fitness-plan          (gym link, e.g. leg power, rotation mobility)
```
