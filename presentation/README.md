# Does self-correction survive self-improvement?

`esr-durability.mp4` is the silent picture master. Start `voiceover.md` at the first frame; the headings are recording cues, not spoken text. The closing question lands before a two-second silent hold. No narration, music or placeholder audio is embedded.

## Rebuild on macOS

Use Python 3.10+, Apple Command Line Tools (`clang++`, Core Graphics and Core Text), macOS Avenir Next and Menlo, and FFmpeg/ffprobe with `libx264` and `drawtext`. No Python packages, external artwork or network required. From the submission repo root:

```sh
work=$(mktemp -d /tmp/esr-flight.XXXXXX)
python3 presentation/render.py preview --work "$work"
caffeinate -dimsu python3 -u presentation/render.py render --work "$work"
python3 presentation/render.py review --work "$work"
```

`preview.png` samples the drawing code. `contact.png` samples the **encoded MP4** at the same moments. Both are in the temporary work directory, alongside the compiled renderer and 15-second chunks. Reuse that directory to resume an interrupted render. Editing the source invalidates all chunks. A completed render replaces the MP4 only after a frame-count and format check. Review also decodes the delivered file. The movie is 4,320 frames at 24 fps, square pixels, 1920 × 1080, BT.709, H.264, yuv420p.

## Edit the animation

`film.cpp` contains the shots, text, chart drawings and cut list (`shots`, in seconds). Each shot receives local time. `world.hpp` draws Kip, the navigator, plus the reef, planets, closet and computer. `ink.hpp` defines the coordinate system, type, easing and paths. `render.py` holds the published values, generates `frozen.hpp` in the work directory and drives the encoder. Change the `TIMES` list to sample other moments (21 ascending timestamps). For a single full-resolution frame, after `preview`, supply its zero-based index:

```sh
"$work/film" 1920 sample 2088 | ffmpeg -v error -f rawvideo -pixel_format bgra -video_size 1920x1080 -i pipe:0 -frames:v 1 -update 1 "$work/frame.png"
```

## Evidence

`python3 presentation/render.py check` reads this repository's history at `742af5e9f9f35a6cd58fb9fc172f81c054164eff` via `git show`, independent of the working tree. It checks the script clock and the data against these frozen files:

- `RESULTS.md` §§2–4 and Appendix A: method, labels, results, limits and hand-picked example. Original ESR method and data: McKenzie et al. (2026), arXiv:2602.06941. Steering features: Goodfire.
- `runs/main/results/summary.json` (analysis source `7a26f62`): `table` for fixed-strength rates and GSM8K; `loop_yields` for matched restart counts and training sizes; `endpoints` for paired contrasts. Percentage-point differences use the reported estimates, not subtraction of rounded labels. A thousand trials were scheduled per checkpoint; the ESR denominator is valid steered trials. There is no per-checkpoint recalibration in these plots.
- `runs/main/figures/fig3_transcript_pair.md`: short excerpts from the M0 and round-two random responses on the same closet prompt, first and final scores. This is an illustration, not an additional estimate.
