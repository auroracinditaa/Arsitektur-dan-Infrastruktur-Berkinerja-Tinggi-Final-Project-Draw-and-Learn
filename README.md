# Arsitektur dan Infrastruktur Berkinerja Tinggi Final Project "Draw and Learn"

**Real-time doodle recognition for a classroom vocabulary game, accelerated with HPC.** A child gets an English word (with an Indonesian hint), draws it, and a CNN guesses the drawing live every 200 ms. The HPC question: how many children can draw at the same time while every guess still comes back within 200 ms?

Final project for the course *Arsitektur dan Infrastruktur Berkinerja Tinggi* (High-Performance Computing Architecture and Infrastructure). Built on the existing open-source app [uvipen/QuickDraw](https://github.com/uvipen/QuickDraw) (its model class is imported unchanged from a local clone, never copied) and the [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset) (345 categories).

| | |
|---|---|
| Final model | `models/quickdraw_345_final.pt`: 345 words. 51.6% top-1 / 71.6% top-3 on 690,000 validation bitmaps; **47.3% / 67.4% on 69,000 real test drawings through the app's recognition path** (the original app's drawing step: 1.8%) |
| Play online | **https://auroracinditaa.github.io/Arsitektur-dan-Infrastruktur-Berkinerja-Tinggi-Final-Project-Draw-and-Learn/** (no install; the AI runs in your browser) |
| HPC panel online | **https://auroracinditaa.github.io/Arsitektur-dan-Infrastruktur-Berkinerja-Tinggi-Final-Project-Draw-and-Learn/stats.html**: live numbers for this device, plus a virtual class on its CPU cores (1 worker vs all, like B0 vs A1) |
| Game | `python game_server.py` → http://localhost:8000 (live HPC panel at `/stats`) |
| Benchmark | `python classroom_bench.py --config B0 ...` (configs B0–A5 below) |

### Run it

```bash
pip install torch opencv-python numpy
git clone --depth 1 https://github.com/uvipen/QuickDraw third_party/QuickDraw   # the existing app's model class
python game_server.py                                                         # play: http://localhost:8000
```

The rest of this README is the project's working notes: every configuration (B0–A5) uses the same model, classroom simulator, recognition server and latency logging.

## Files

| File | What it does | Who runs it |
|---|---|---|
| `download_data.py` | Downloads the Quick, Draw! bitmaps (training) and Sketch-RNN stroke files (classroom replay + accuracy test) | Everyone, once per Colab session |
| `train_345.py` | Trains the upstream QuickDraw CNN once on 345 words → `models/quickdraw_345.pt` | Aurora, once |
| `evaluate_accuracy.py` | Top-1/top-3 accuracy through the app's recognition path; compares two configs (e.g. FP32 vs FP16) | Everyone, for the accuracy check |
| `classroom_bench.py` | Classroom simulator + server + latency logging; writes `results/summary.csv` | Dwi (B0, A1), Devina (A2), template for A3–A5 |
| `dal_common.py` | Shared rendering, model loading, stroke helpers | Imported by everything |
| `notebooks/week1_aurora_colab.ipynb` | Colab notebook: setup → download → train → accuracy → B0 smoke test | Aurora |
| `game_server.py` + `game/index.html` | The Week 3 game: draw the word, the AI guesses live, points + class leaderboard | Demo day |
| `make_static.py` + `game/engine.js` → `docs/` | The online version on GitHub Pages: the same game with the CNN running in the player's browser | After changing the game or the model |
| `game/classroom.js` + `game/hpc_worker.js` + `game/replay_drawings.json` | The online HPC panel's classroom simulator: virtual children on Web Workers (one per CPU core) | Demo day, online |
| `game/stats.html` (`/stats`) + `game_load.py` | Live HPC panel for the demo (players, guesses/s, response time vs 200 ms) and a virtual class that drives it | Demo day |
| `game_words.py` | Measures every easy word with the game's rules and keeps the ones the model recognises well → `game/word_list.json` | Aurora, after each new model |

## The game (Week 3)

```bash
python game_server.py                    # then open http://localhost:8000
python game_server.py --host 0.0.0.0     # phones/laptops on the same Wi-Fi open http://<this laptop's IP>:8000
python game_load.py --children 5,15,30,60 --step 20   # virtual class for the demo (needs stroke files)
```

**Live HPC panel: http://localhost:8000/stats.** Shows, updated every second: players drawing now, guesses per second, response time p50/p95 measured in each player's browser, % answered within the 200 ms deadline (with a ✓/! status), and where the server time goes (waiting for the model / drawing the 28×28 image / CNN), plus 60-second charts and a table view. When "waiting" climbs, guesses are queueing for the single model: exactly the problem configs A1–A5 address. For a demo without 30 real children, `game_load.py` replays real Quick, Draw! drawings as N virtual children (same drawing speed and 200 ms guess rate as `classroom_bench.py`). First run on the M2 laptop, single model (B0-style): 60 virtual children → 247 guesses/s, p95 10.6 ms, 99.1% within 200 ms (one ~400 ms spike when 30 children joined at once). It is a demo tool; the report's numbers come from `classroom_bench.py`.

Needs only the model (`models/quickdraw_345_final.pt`; every script uses it automatically when it exists, otherwise `models/quickdraw_345.pt`) and the cloned upstream repo in `third_party/QuickDraw`; no data download.

- **Finish drawing.** Live guesses are shown while drawing but never score. The drawing is judged only when the child presses **Finish drawing** (rules in `game_server.judge`, served at `/api/judge`):
  - **Correct ✓** (full points): the AI's top guess, at least 15% sure.
  - **Close enough 👍** (60% of the points): the AI's 2nd guess, at least 15% sure.
  - **Almost!**: the 2nd/3rd guess but less sure ("I can see a bit of a snake. Add one more detail!"). Counts as a wrong try.
  - **Oops ✗** for a scribble, **Not yet ✗** otherwise ("That looks more like a banana to me. What makes a snake different?"). The AI's top 3 guesses are shown after every Finish. The child can fix the drawing and finish again; each wrong try costs 30 points.
- **Only words the model knows well.** `game_words.py` replays 200 real test drawings per easy word through the same judging rule and drops words accepted less than 60% of the time; the result is `game/word_list.json`, which the server loads on start. Run it again when the model changes (`python download_data.py --what sketch --categories game`, then `python game_words.py`). With the final model it dropped 12 of 88 words (frog 5.5%, dog 9.5%, mouse 18%, bear 27.5%, bird, pig, key, rabbit, elephant, lion, crab, watermelon).
- **No cheating with scribbles.** The AI waits until there is enough ink (line length ≥ ¼ of the canvas width, drawing ≥ 15% of it), and the Quick, Draw! scribble classes `squiggle` and `zigzag` are always allowed as answers but never given as words. (`line` was dropped as a trap: it was swallowing snakes.)
- **Measured (final model, easy mode, 76 kept words, 200 test drawings per word):** a real drawing of the right word is accepted 83.1% of the time (56% with the earlier strict rule), a real drawing of a *different* word 0.48%, random scribbles 0.6%.
- **Eraser** (button or E) rubs out just the part it touches; a line cut in the middle becomes two lines, and the AI sees the erased drawing. **Undo** (button or Ctrl/Cmd+Z) steps back through lines, shapes, fills, erasing and Clear.
- **Colours and shapes.** 8 pen colours, a **Fill** tool (paint bucket: tap inside a closed area) and **Line / Circle / Rectangle / Triangle** tools (drag to draw; keys P F L C R T E). Shapes become ordinary strokes, so the AI sees them and the Eraser works on them. Colours and fill paint are only on the child's screen: the server receives the same stroke points as before, so recognition, judging and the benchmark are unchanged, and colouring in can't help pass the minimum-ink rule.
- 6 words per game, 30 s each. Easy words (76, with Indonesian hints) or all 345. In easy mode the AI only chooses among the easy words + scribble classes (the CNN still scores all 345; the others are masked out).
- While the child draws, the page sends the strokes every 200 ms (the same rate the benchmark simulates) and shows the top-3 guesses and the round-trip time.
- Points: 100 + 10 per second left − 30 per wrong try (at least 50), × 0.6 for "close enough", +25 per streak step. Scores go to a class leaderboard (`results/leaderboard.json`).
- Every live guess is logged to `results/game_guesses.csv` (render ms, CNN ms), so the demo also gives real-play timings for the report.
- Same recognition step as the benchmark (`dal_common.preprocess`); `--device cuda` and `--preprocess upstream` work too.

### Online version (GitHub Pages)

**Play: https://auroracinditaa.github.io/Arsitektur-dan-Infrastruktur-Berkinerja-Tinggi-Final-Project-Draw-and-Learn/** on any phone or laptop, nothing to install.

GitHub Pages only serves files, so the online version has no Python server: `game/engine.js` runs the same trained CNN inside the player's browser (about 10–20 ms per guess on a laptop) and answers the game's `/api/...` requests on the device. `make_static.py` exports the model weights (`docs/model.bin`, 2.7 MB), the easy word list and the judging thresholds from the same code `game_server.py` uses, and copies the game page into `docs/`. After changing the game or the model:

```bash
python make_static.py              # rebuilds docs/
python -m http.server -d docs      # try it at http://localhost:8000, then commit docs/
```

- **Same answers as the server.** The browser draws the 28×28 image the way `dal_common.render_bitmap` does (OpenCV's anti-aliased 13 px line matches a 15.25 px canvas line). On 275 real test drawings (10 words + scribbles), the browser and Python agree on the top guess for 260 (94.5%) and on the Finish verdict for 266 (96.7%); the mean pixel difference is 0.6/255. Where they differ the drawing is borderline, and accuracy is the same (the browser was right on 2 drawings Python missed and wrong on 4 Python got).
- **Online HPC panel (`stats.html`).** The same panel as the server's `/stats`, answered by `engine.js` on the device: it shows the guesses made in this browser (the game in any tab reaches the panel over a `BroadcastChannel`). Because one browser is only one player, it can also **simulate a class on this device**: `classroom.js` runs N virtual children with `game_load.py`'s rules (real Quick, Draw! test drawings from `replay_drawings.json`, 300 px/s, a guess every 200 ms, waiting for each answer) and sends their guesses to Web Workers (`hpc_worker.js`), each a CPU core running the same recognition steps. One worker answers one guess at a time (like B0); more workers answer in parallel (like A1). Each run has a 5 s warm-up and 20 s measured, and lands in a results table. First run on the M2 laptop (8 threads, Chrome), 100 virtual children: 1 worker 154 guesses/s, p95 608 ms, 0% within 200 ms (the queue grows); 7 workers 422 guesses/s, p95 18.6 ms, 100% within 200 ms. In the browser a guess takes about 5–10 ms (slower than Python), so the queue appears at smaller classes than on the server. These are demo numbers for whichever device opens the page; the report's numbers come from `classroom_bench.py`.
- **What it leaves out:** the guess log and the shared class leaderboard need the server. Online, the best scores are kept per device. For the classroom measurements, use `game_server.py` and `classroom_bench.py`.
- `Dockerfile` and `render.yaml` package the full server for a container host (Render); not used for the public link because those hosts need a payment card.

The upstream repo is not copied here. The notebook clones it into `third_party/QuickDraw`, and the model class is imported from it unchanged.

## Quick start (Colab, T4 GPU)

1. Upload this folder to `MyDrive/draw-and-learn`.
2. Open `notebooks/week1_aurora_colab.ipynb` in Colab and run the cells in order.

Or by hand:

```bash
git clone --depth 1 https://github.com/uvipen/QuickDraw third_party/QuickDraw
python download_data.py                      # all 345 categories
python train_345.py --upstream-format        # ~once, on a GPU
python evaluate_accuracy.py --per-class 500  # quick accuracy estimate
python classroom_bench.py --config B0 --children 1,5,10,20,30,45,60 --repeats 3
```

For a quick test with 3 categories: `python download_data.py --categories cat,apple,umbrella --per-class 3000`, then the same commands.

## How the classroom benchmark works

- **Simulator.** Each virtual child draws real Quick, Draw! test drawings one after another at 300 px/s, pausing 0.25 s between strokes and 1 s between drawings. While drawing, the child asks for a guess every 200 ms with the strokes drawn so far. Request times come from a fixed seed that depends only on the class size, so every config gets identical requests.
- **Server.** Worker processes take requests from a queue, draw the strokes into a 28×28 image the same way the training bitmaps were made (`--preprocess matched`, the default), and run the CNN. `--preprocess upstream` uses the existing app's path instead (480×640 canvas, 5 px lines, crop, stretch to 28×28); see "What I changed" for why it isn't the default.
- **Timestamps per guess.** Sent, start, render done, CNN done, answer received. These give queue / render / CNN / return time and the total latency.
- **Per run.** 10 s warm-up + 60 s measured. A class size counts as **served** if p95 latency < 200 ms and no guess goes unanswered.
- **Output.** `results/summary.csv` gets one row per run (p50/p95/p99, throughput, time breakdown, GPU utilisation, queue-growth trend, simulator send lag). `results/requests/*.csv` holds every single guess, for plots.

Useful columns:
- `p50_trend_ms`: median latency at the end of the run minus at the start. Large and positive means the queue keeps growing, so the server is overloaded.
- `send_lag_p95_ms`: how late the simulator sends requests. If this grows past a few ms, the simulator is fighting the server for CPU (a risk listed in the proposal).

### Adding your configuration
- **A1 (Dwi):** `--workers 2` (or more). Each worker is a separate process with 1 thread.
- **A2 (Devina):** `--device cuda`.
- **A3 batching, A4 FP16 (Devina), A5 two GPUs (Aufaa):** copy `server_main` in `classroom_bench.py`. A3: take every request that arrives within a short window, render them (in parallel), and run one batched CNN call. A4: `model.half()` and half inputs. A5: two servers, one per GPU, each with its own queue, and route children by `child % 2`. Keep the same timestamps so the CSV stays comparable.

## What I changed from upstream (list these in the report)

1. **Training data loading.** Upstream `src/dataset.py` calls `np.load()` on a whole ~95 MB category file *for every image*, which is far too slow for 345 categories. `train_345.py` loads everything into memory once. Model, loss, optimiser, learning rate, batch size, epochs, early stopping and the 8:2 split are unchanged.
2. **Pixel scaling.** Upstream training divides pixels by 255, but the upstream app feeds raw 0–255 values. We divide by 255 by default; `--no-normalize` reproduces the app exactly. In a 3-category test both gave the same accuracy (the conv layers have no bias, so scaling barely matters).
3. **Checkpoint format.** We save weights + category list (`state_dict`), which loads on current PyTorch. `--upstream-format` also writes a whole-model file for the upstream apps.
4. **Drawing step before the CNN (important).** The upstream app shrinks a 5 px line on a 640×480 canvas about 9×, which leaves 1-pixel lines, and stretches the drawing to fill the square. The training bitmaps have thick, soft lines and keep the drawing's shape. With upstream's 20 words this still works; with 345 words it fails: **1.46% top-1** on the full test set on Colab (epoch-1 model, which scores 45% on training-style images). `render_bitmap()` in `dal_common.py` draws the strokes like the training bitmaps (longest side fills the square, short side centred, 13 px anti-aliased pen on 256×256, area-shrink to 26×26, 1 px border). On the 3-word test it raises accuracy from 85% to 95%. **Colab, 345 words, epoch-6 model (47.8% on validation bitmaps), 200 test drawings per word: matched 42.25% top-1 / 63.20% top-3 vs upstream 1.20% / 3.76%.** **Final model, same 69,000 test drawings: matched 47.29% top-1 / 67.37% top-3 vs upstream 1.81% / 4.53%.** It is also cheaper (≈1.0 ms vs ≈1.8 ms per guess on the M2). All configs use it by default; `--preprocess upstream` keeps the original for comparison.
5. **Model: ReLU between the fully connected layers.** Upstream `src/model.py` has no activation between fc1, fc2 and fc3, so they act as one linear layer through a 128-wide bottleneck. With 345 words the upstream model stopped improving after epoch 2 (best 47.8% validation top-1 at epoch 6). `--arch relu` (now the default, see `build_model()` in `dal_common.py`) adds a ReLU after fc1 and fc2: same layers, same parameter count, same state_dict keys, practically the same compute, so benchmark timings are unaffected. First epoch on Colab: 48.21% validation top-1 (upstream architecture: 44.91%). **Final model** (`models/quickdraw_345.pt`, best validation loss, epoch 6 of the second full run): **51.60% top-1 / 71.59% top-3** on the 690,000 validation bitmaps (upstream architecture: best 47.8%). An earlier ReLU run reached 51.66% at epoch 9, so this small CNN levels off around 51-52% on 345 words. `--arch upstream` trains the original. The old model is kept as `models/quickdraw_345_upstream_epoch6.pt`.
6. **Note for the proposal:** upstream `train.py` trains on the 28×28 **bitmap** `.npy` files, not the Sketch-RNN `.npz` files. We use the bitmaps for training and the `.npz` stroke files for the classroom replay and the accuracy test.

## Findings from the local smoke test (Apple M2, 3 categories)

These are early numbers from a laptop, not results. Run them again on Colab.

- **Everything works end to end:** download, train, accuracy check, classroom benchmark, overload detection.
- **B0 is fast:** about 1 ms per guess (render ≈ 0.8 ms, CNN ≈ 0.2 ms). B0 served **200 children**, failed at 300, and maxed out at about 1,000 guesses/s.
- **The bottleneck is stroke rendering, not the CNN.** That means the GPU (A2) and batching (A3) will probably help less than the proposal expects, and parallel CPU workers (A1) more. This is a good Amdahl's Law story, but some hypotheses may need rewording after the Colab B0 run.
- **Accuracy gap from the app's preprocessing.** Through the app's render path, accuracy was 88% vs 97% on training-style bitmaps. The app stretches each drawing to fill the square and shrinks it in a way that leaves thin, broken lines. With 345 words this gap became a collapse, so the default drawing step was changed (see "What I changed", item 4).

### Is the classroom big enough? Yes, on Colab
First Colab smoke test (T4 runtime, 2 vCPU, upstream drawing step, epoch-1 model): B0 served **30 children** (p95 12 ms) and failed at **60** (p95 294 ms) and 120. Per guess: render ≈2.2 ms, CNN ≈1.2 ms. Colab's CPU is about 2× slower than the M2, so a class of 30 sits right at B0's limit, which suits the experiment. Re-run B0 with the default (matched) drawing step before comparing configs.
