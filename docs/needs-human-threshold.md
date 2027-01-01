# `needs_human` and the flagged-course threshold

`cogo_assemble.py` reports `report.needs_human` plus `report.needs_human_reasons`
(a list) and `report.flagged_course_fraction`. It fires when ANY of these hold:

| reason | meaning |
|---|---|
| `no_courses_read` | no course was read at all |
| `no_faces_found` | the planar arrangement has no closed face |
| `faces_not_fully_coursed:k/n` | some face has an edge without a complete (bearing + distance) course, so its traverse cannot close |
| `rings_beyond_tolerance:n` / `links_beyond_tolerance:n` | a closed ring / link misclosed (the only trigger before this change) |
| `rotation_inliers_low:a/b` | the sheet-rotation fit explains < 70 % of bearings |
| `flagged_courses:a/b>X%` | flagged courses / courses > `FLAGGED_COURSE_FRACTION_MAX` |

Why: closure was the only gate, so an assembly that never closed anything
(`rings_closed = 0`) reported `needs_human = False` because nothing was *measured*
to misclose. Unclosed is not the same as closed-and-good.

## `FLAGGED_COURSE_FRACTION_MAX = 0.50`

Dev data only (no Wyoming sheet, no 482, none of the frozen NCDOT/Adams sheets).
Edge-crop assembly (`assoc_study --crop-edges` + 7B reads, current `main` assembler
vs this change), two dev sheets:

| sheet | courses | flagged (main) | flagged (this PR) | complete b+d courses (main -> PR) | faces coursed |
|---|---|---|---|---|---|
| adams_prc2025 p1 | 94 -> 104 | 93 | 103 (99 %) | 39 -> 60 | 0/39 |
| ncdot_johnston_br_0086 p5 | 40 -> 37 | 39 | 37 (100 %) | 21 -> 19 | 0/47 |
| adams_prc2025, ORACLE reads from the PDF text layer | 32 | 32 | 32 (100 %) | - | 0/39 |

Finding: on dev the flagged fraction is saturated (>= 0.99) even when the reads
are oracle-clean (flags come from partial courses and the `distance_vs_length`
check against a scale that is itself fit from partly-wrong associations). So the
fraction cannot yet discriminate good from bad assemblies on dev data; any value
in (0, 0.99) behaves identically there. `0.50` ("a majority of courses carry a
flag") is the plain-reading backstop, and the face / ring rules carry the weight.
Re-calibrate it after the scale fit and association (fixes #3-5) land and the
fraction has spread. The constant is named so that is a one-line change; it can
also be passed to `needs_human_reasons(..., flagged_max=)`.
