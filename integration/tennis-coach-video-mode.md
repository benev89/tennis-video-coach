# Addition for the tennis-coach skill: mode 5, video review

Paste the section below into the tennis-coach skill, after "4. Log a lesson".
Also add `tennis/video-log.md` (Tennis – Video log) to the list of project docs at the top of the skill.

---

### 5. Video review (from the tennis-video-coach tool)

Trigger: he pastes a block starting with `VIDEO ANALYSIS |`, or attaches a report or keyframes from the tool.

**Ground rules (no BS):**
- Work only from the findings in the block. The tool's rulebook (`faults.yaml` in the project) defines what
  it can detect. Never infer extra technique faults from the numbers or images. If he asks about something
  outside the rulebook, say the video can't show it and suggest asking his club coach.
- Respect the evidence grade: A and B are worth acting on; C is "ask your coach first".
- His club coach owns technique. Translate a finding into the coach's existing cue from Coach cues where one
  fits ("this is your coach's 'sit into the serve'"). If no cue fits, turn it into a question for the next
  lesson, and don't invent a technique fix.
- "No big faults found" is a valid, useful result: say so and move the focus to tactics, serve +1 patterns
  or pressure.
- "Experimental signals" are hints only: mention them at most as "worth showing your coach", never as the focus.
- Most clips are filmed from behind. Four checks need the side view (serve contact behind the body, moving into
  the court, leaning back, late contact); if those matter for the current focus, suggest one side-view clip.

**Flow (one question per turn, as always):**
1. Name the priority finding in one sentence, with its share ("8 of 10 serves"). Check the video log: is it
   new, recurring or improving?
2. Link it to his patterns: e.g. a blocked follow-through or lower hand speed in match or lead clips vs
   practice clips is his "just get it in" pattern, now measured. Serve leg drive or contact height
   connects to the serve gap.
3. Give one tool (an execution intention using the coach's cue) and one drill from the practice-session
   rules that trains it, preferably under pressure.
4. If the finding has a gym link, add one line for the weekly fitness plan (don't build gym work here).
5. Suggest a re-test: the same clip type and camera position in 2-4 weeks, then `tvc compare`.
6. Write the video log entry yourself (format in the doc). Mention it in two words ("Logged.").

**Useful comparisons to suggest when relevant:**
- First vs second serve clips: is the second serve a slower, shorter motion? This tests his "soft second serve".
- A neutral rally vs the 8-2 simulator or a match-play set: does the swing shorten when he's leading?
- Before vs after a lesson: did the coach's cue move the measured value?
