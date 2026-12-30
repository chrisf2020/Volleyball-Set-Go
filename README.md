# Volleyball Set Go

Review local volleyball video, correct estimated contacts and keep a manual scorebook. The dashboard runs on your computer. Save your exports before stopping the server. Manual entries and timeline corrections live in memory for the current session.

Application code lives in `volleyball_set_go/`, and tests live in `tests/`. Video and model files remain outside the source package.

## Run a short review

For a fresh clone, follow [Options and setup](#options-and-setup) first. Videos and model weights are excluded from Git. Replace the example input paths below with your own local videos. The default models are `yolov8n.pt` and `yolov8n-pose.pt`.

From this directory, run

```bash
.venv/bin/python main.py --input "test_videos/paris_vs_chaumont_block.webm" --max-seconds 10 --no-score-ocr
```

Open [the local dashboard](http://127.0.0.1:8767/). Use **Show tracking** for the analysis feed, or play the original with optional overlays. The original recording can play ahead of the analysis. Use the displayed cutoff to tell how far the statistics have progressed.

To analyze a local broadcast with scoreboard recognition enabled, run

```bash
.venv/bin/python main.py --input "volleyball_PS_vs_NB .mp4"
```

For a video-only run without the dashboard, supply an output path.

```bash
.venv/bin/python main.py --input "test_videos/chaumont_vs_fakel_challenge_cup.ogv" --no-display --no-score-ocr --output review.mp4
```

The dashboard creates a new `<input>_tracked.mp4`, adding a numeric suffix if the name exists. An explicit `--output` can replace an existing output after successful processing. The input path is protected. The annotated MP4 uses OpenCV's mp4v encoder and has no audio. Browser codec support varies. Use **Download MP4** if the browser cannot play it.

## Interpret the results

| Display | What it represents |
| --- | --- |
| No score | No accepted reading or logged point. A dash indicates an unavailable value. |
| Scoreboard OCR | Last stable score read from a horizontal broadcast graphic. It can lag behind play. Verify both names and digits. |
| Floor estimate | Possible point inferred from a bounce or stop near the estimated floor. A lost ball alone does not award a point. |
| Manual | Adding a point starts from the displayed score, or zero if unavailable. Reset starts at zero. Resume automatic scoring discards manual points and rotation history. |
| Side estimates | A is image left and B is image right. Teams can change ends, and broadcast order can differ. Track IDs can also change, and do not identify jerseys. |
| Motion preview | An independent motion estimate ahead of processing. It can follow a moving person or background feature. It contributes no contacts or speed samples. |

The timeline and contact counters follow the playhead. The score, spatial tables and exports cover the analysis so far. Select a timeline row to replay the action. Editing or removing a contact updates the dashboard and exports. Previously encoded MP4 frames retain their original overlays. Groups use gaps over eight seconds and can split or combine actual rallies.

**Enter one outcome per attack.** Kill, In play and Attack error each add an attempt. Kill rate is kills divided by attempts. Hitting efficiency is (kills − attack errors) divided by attempts, following the [NCAA volleyball statistics rules](https://s3.amazonaws.com/fs.ncaa.org/Docs/stats/Stats_Manuals/Volleyball.pdf#page=5). A score change by itself does not establish a kill. Block includes one attempt. Serve in and Serve err each add a serve. Manual counts begin at zero and reflect only the events entered.

**Use a wide side view for court analysis.** The model approximates an 18 × 9 m court using a rectangle. It places the attack lines 3 m from the center, following the [FIVB court diagram](https://www.fivb.com/wp-content/uploads/2025/01/FIVB-Volleyball_Rules2025_2028-EN-v05.pdf#page=66). The six bins use three equal lateral bands and the estimated foot position at contact. They do not establish legal rotational positions. Manual rotations start at R1 unless adjusted. The first manual point establishes service. After that, a team advances when it [wins service back](https://www.fivb.com/volleyball/the-game/).

Ball speed uses two-dimensional image displacement and the apparent court length. Perspective, camera motion, airborne trajectories and incorrect court masks can distort these estimates. The average includes accepted samples across the run. The 5–145 km/h acceptance range is a tracking heuristic. The app rejects outliers instead of counting them as peaks. Player distance also filters small changes and large jumps. Missing measurements remain blank. Direction lines show a short projection of image motion. The dashboard shows up to 12 tracks and the latest 120 shot records.

## Options and setup

Run `python main.py --help` for all options. Camera indices such as `--input 0` use the live feed. Scoreboard recognition runs on files by default. `--ocr` adds an initial team-name scan. Use `--no-score-ocr --no-ocr` to disable both. EasyOCR may need to download recognition weights on first use.

The default ball model uses the general sports-ball class. It can miss small or blurred balls. For custom weights, specify `--ball-model` and the correct `--ball-class-id` from that model. Adjust `--ball-imgsz` and `--pose-imgsz` to change inference resolution. `--frame-stride 1` analyzes every frame. Automatic sampling uses every second frame at 50 fps or above. Playback holds each analyzed overlay until the next sample. Increasing the stride can miss short contacts.

CSV includes the score source, manual stats, contact totals and timeline. JSON includes spatial estimates and processing status. Report opens a printable HTML file. The experimental DVW export uses track IDs and camera sides. Its compatibility with Data Volley has not been verified.

For a clean environment, use Python 3.10 or newer with compatible PyTorch and OpenCV packages. The existing workspace was tested with Python 3.13. From a fresh project copy, run

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
node tests/test_playback.cjs
```

The Node check uses simulated media clocks. The tests exercise code behavior. Measuring detection accuracy would require independently labeled match footage.
