# Carcassonne BGA Bot

A two-player Carcassonne bot for the standard 72-tile base game with farmers. The engine follows Board Game Arena's tile visibility, drawing rules, and final-score tie-break.

## Project status

- Rules engine, BGA replay recorder and verifier, and an automated test suite.
- Board analysis with tile counts, draw odds, field control, end-game scores, and placement previews based on the player's visible information.
- TensorFlow/Keras policy and value model, Monte Carlo search, and resumable self-play training with checkpoint evaluation.
- Chrome live-play bridge for two-player base Carcassonne with farmers.

Planned work includes longer training runs and a local play UI.

## Training setup

**Use Ubuntu 24.04 under WSL2 for CPU training on Windows.** The Ubuntu CPU setup was fastest in the project's benchmark. You can keep editing the repository in VS Code on Windows. Ubuntu can open the same files on `/mnt/t/`, including the checkpoints and game logs in `runs/`.

### Ubuntu on WSL2

To set up WSL2 on a new Windows machine, run `wsl --install -d Ubuntu-24.04` in administrator PowerShell. Restart if prompted, then launch Ubuntu and complete its first-run setup. [Microsoft WSL setup](https://learn.microsoft.com/windows/wsl/install)

Run the following in Ubuntu. Adjust the repository path if it is on another drive.

```bash
sudo apt update
sudo apt install python3-venv
cd /mnt/t/Mess/Carcassonne_BGA_bot
python3 -m venv ~/.venvs/carcassonne
source ~/.venvs/carcassonne/bin/activate
python -m pip install -r requirements-training.txt
```

Run the training commands below from the repository with this environment active. In a new Ubuntu terminal, activate it again with `source ~/.venvs/carcassonne/bin/activate`.

### Native Windows

If you prefer native Windows, use the Python 3.10.11 environment in `.venv` and install the same CPU requirements from the repository root.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-training.txt
```

Use `.\.venv\Scripts\python.exe` in place of `python` in the examples below.

## Rules engine

The engine runs two-player base Carcassonne with farmers. One of the 72 base tiles is placed before the first turn. Each player starts with seven playable meeples and one held tile, leaving 69 tiles in the pile. The game uses a board large enough for every possible chain of base tiles.

The engine uses the standard library. Run its tests from the repository root with the same Python environment you use for training.

```bash
python -m unittest discover -s carcassonne/tests -t . -p '*_test.py'
```

The entry point is `carcassonne.carcassonne_game.CarcassonneGame`. Use `CarcassonneGame(seed=7)` for a repeatable shuffle, `get_possible_actions()` to enumerate actions, and `step(player, action)` to apply one. A player draws their next tile after resolving their meeple choice and turn scoring. A sole `PassAction` in the tile phase discards an unplaceable tile and draws a replacement for the same player while the pile has tiles. Once the pile is empty, players finish using their held tiles. `is_finished()` identifies the final state, and `state.scores` holds each player's score. `get_winner()` applies BGA's tie-break, which awards equal final scores to the player who started second.

Use `get_observation(player)` for a player view. It includes their `held_tile` during either player's turn, both public hand sizes, the pile size, and the history of visible `discarded_tiles`. `opponent_tile` shows the opponent's held tile while the opponent is on turn and still has the tile in hand. `state.to_json()` is for saving the full engine state and includes both hands and the pile order.

## Board statistics and placement previews

`analyze_position(observation)` uses the same player observation. `inventory.by_type` gives the exact on-board and never-placed counts for every base tile type, along with counts for visible hands, known discards, and available copies. Live counts include hands and the pile. If a discard identity is missing, the analysis reports lower and upper bounds. The next-draw odds use the unseen inventory, including hidden hand slots, assuming an exchangeable shuffle. Longer-range odds assume fixed square neighbors and ordinary turns without replacement draws. A caller can pass a different number of pile draws to `SquareFit.odds_after_draws()` or `TileInventory.availability()`.

`fits` maps empty squares adjacent to the board to fitting types and rotations, copy counts, and draw odds. `fields` identifies every connected field by its tile sections and reports farmers, control, adjacent completed and unfinished cities, potential points, and points awarded. `projected_scores` gives both players' totals if the game ended on this board with the meeples already present.

```python
from carcassonne.board_analysis import analyze_position
from carcassonne.carcassonne_game import CarcassonneGame

game = CarcassonneGame(seed=7)
analysis = analyze_position(game.get_observation(game.get_current_player()))
preview = analysis.preview(game.get_possible_actions()[0])
print(analysis.inventory.by_type["straight_road"])
print(analysis.projected_scores, preview.projected_scores)
print(preview.meeple_projections)
```

`preview` uses the observer's visible tile. It exposes the same inventory, fit map, and fields for the staged board. `meeple_projections` gives the end-now scores for every legal meeple choice, including passing. `after_meeple(action)` also exposes the resulting field control and scoring. Previews leave the game untouched and never draw a tile.

## Policy and value model

The TensorFlow/Keras model supports the same two-player, 72-tile base game with farmers. It represents the occupied board and its frontier in a variable-size tensor. It uses the tile inventory, fit and odds maps, field statistics, projected scores, and the changes from each legal placement. It scores the engine's exact legal actions and predicts win or loss from the acting player's perspective. The acting player sees whether they started second for the final-score tie-break. Earlier three-outcome checkpoints need a new model because the inputs and value output changed.

```bash
python -m unittest training.model_test
```

```python
from carcassonne.carcassonne_game import CarcassonneGame
from training.encoding import encode_position
from training.model import PolicyValueModel

game = CarcassonneGame(seed=7)
model = PolicyValueModel()
player = game.get_current_player()
position = encode_position(game.get_observation(player), game.get_possible_actions())
prediction = model.predict(position)
```

`prediction.policy` maps engine actions to probabilities. `prediction.outcomes` maps `Outcome` values to probabilities. For training, pass `TrainingExample(position, policy_weights, outcome)` objects to `model.train_batch()`. Use `Outcome.from_scores(final_scores, player, first_player=first_player)` with the player who acted at that example and the game's starting player. The model accepts positions with different board sizes and action counts in the same batch. `model.save("model.keras")` and `PolicyValueModel.load("model.keras")` preserve weights and optimizer state.

## Search and self-play smoke check

```bash
python -m training.self_play --smoke --seed 7
```

The command plays one game with two simulations per decision and up to 12 decisions per simulation. It fits one batch of eight positions, then saves and reloads a checkpoint in `runs/smoke-7/`. Choose a new directory with `--output-dir` to repeat the run. `report.json` records the seed, search settings, final score, winner, and training loss.
`game-000001.json` contains the move log for the smoke game.

`MonteCarloSearch.search()` takes the acting player's observation and the legal action list. It samples hidden hands and draws from the unseen inventory, and each simulated opponent responds using their own legal view. `run_iteration()` collects games at fixed weights and trains on the visit probabilities and BGA-resolved final results. The first iteration uses uniform move preferences and bounded rollouts. Later iterations can guide the search with the learned policy and value.

## Start and resume training

Start a new run, then resume it to a new **total** iteration count.

```bash
python -m training.runner start --run-dir runs/pilot --iterations 1 --seed 7 --device cpu
python -m training.runner resume --run-dir runs/pilot --iterations 2 --device cpu
```

For this workspace's Ubuntu installation at `/opt/carcassonne-gpu`, you can resume `quality-7` directly from the PowerShell terminal inside Windows VS Code.

```powershell
wsl -d Ubuntu-24.04 --cd /mnt/t/Mess/Carcassonne_BGA_bot --exec /opt/carcassonne-gpu/bin/python -m training.runner resume --run-dir runs/quality-7 --iterations 6 --device cpu
```

The defaults are one self-play game and one update on eight positions per iteration, with two search simulations and a depth of 12. Set `--games`, `--updates`, `--batch-size`, `--simulations`, `--max-depth`, and `--exploration` when starting a run. `run.json` saves those settings. Each numbered iteration directory holds the `.keras` checkpoint and `report.json` with game seeds, scores, losses, optimizer steps, and elapsed time. The checkpoint at `iteration-000000` contains the starting weights.

The terminal shows the current game and a progress bar based on tiles resolved. Overall progress includes completed iterations, self-play tiles, weight updates, and checkpoint saves. When output is redirected, the trainer writes game milestones as separate lines.

Each completed iteration also saves one move log per self-play game, beginning with `game-000001.json`. Find the filename in the game's `replay` field in `report.json`. The log lists every decision in order, including tile placements, meeple placements and passes, and discarded tiles. Each entry gives the player, phase, action, and both scores after that action. Tile coordinates are `[row, column]` with the starting tile at `[71, 71]` and rotations in clockwise quarter turns. To replay a log in Python, construct `CarcassonneGame(seed=log["seed"])` and call `game.step(move["player"], action_from_json(move["action"]))` for each entry in `log["moves"]`. Import `action_from_json` from `carcassonne.carcassonne_game_state`.

The log's `summary` gives each player's rank, final score, points from roads, cities, monasteries, and fields, and number of meeples placed. `remaining_meeples` counts the meeples in reserve when the last turn ends, before final scoring returns pieces from the board.

Press Ctrl+C to stop. `resume` loads the last complete checkpoint and repeats any unfinished iteration with the same seeds. Completed checkpoints stay available for comparison. Give `start` a new directory each time. To move an existing run from Windows to Ubuntu, stop the Windows trainer and use `resume` with the same run directory.

### Play games in parallel

Add `--workers 2` to `start` or `resume` to play two self-play games at once. Each worker runs search and model predictions on the CPU with three TensorFlow threads. All workers use the same starting weights. After collecting all games, the main trainer updates the model on the selected `--device`. The run keeps its saved game count and search settings.

The worker mode gives each game its own repeatable random stream. Use `--workers 1` when comparing speed with `--workers 2` under the same seed. Omitting `--workers` uses the original serial seed schedule. When resuming an interrupted worker run, include `--workers` again.

## Optional NVIDIA GPU support

The trainer uses the CPU by default. `start`, `resume`, `evaluate`, and the self-play smoke check accept `--device gpu`. GPU mode checks that TensorFlow can run a calculation on the GPU before it opens the training run. It grows GPU memory as needed and uses float32 precision for model operations.

With [Ubuntu on WSL2](#ubuntu-on-wsl2) set up and a current NVIDIA Windows driver installed, create a separate environment for GPU experiments. Run these commands from the repository in Ubuntu. [TensorFlow GPU setup](https://www.tensorflow.org/install/pip#windows-wsl2)

```bash
python3 -m venv ~/.venvs/carcassonne-gpu
source ~/.venvs/carcassonne-gpu/bin/activate
python -m pip install -r requirements-training-gpu.txt
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

To compare CPU and GPU search, run both commands in this same Ubuntu environment. The benchmark uses three fixed positions from a saved game and the same checkpoint and search settings for both devices. Choose unused report filenames when repeating the benchmark.

```bash
python -m training.benchmark --run-dir runs/quality-7 --iteration 2 --device cpu --report runs/quality-7/benchmark-wsl-cpu.json
python -m training.benchmark --run-dir runs/quality-7 --iteration 2 --device gpu --report runs/quality-7/benchmark-wsl-gpu.json --compare runs/quality-7/benchmark-wsl-cpu.json
```

## Compare checkpoints

```bash
python -m training.runner evaluate --checkpoint runs/pilot/iteration-000002/model.keras --pairs 1 --report runs/pilot/vs-random.json
python -m training.runner evaluate --checkpoint runs/pilot/iteration-000002/model.keras --opponent-checkpoint runs/pilot/iteration-000001/model.keras --pairs 1
```

The random opponent picks uniformly from the engine's legal actions. `--opponent-checkpoint` uses a saved model instead. Each pair uses the same starting tile shuffle twice and swaps seats. Both checkpoint players use the same search settings, with training exploration disabled. Evaluation derives deals from its own `--seed` and reports the settings, score differences, and win rates for each seat and overall. Use the same evaluation seed, pair count, and search settings to compare checkpoints.

Evaluation shows a combined progress bar and saves a replay for every game, including each player's score breakdown. Add `--workers 4` to evaluate four games at once using CPU processes. Evaluation also supports `--device cpu` or `--device gpu` for serial evaluation. Worker processes run on CPU. When `--report` is supplied, game logs are saved in a sibling folder named after the report with `-games` appended. Otherwise, a new evaluation folder is created beside the candidate checkpoint. Each game's `replay` field gives its path relative to the report.

For example, from a VS Code PowerShell terminal, compare iteration 6 against the initial model using Ubuntu and four workers:

```powershell
wsl -d Ubuntu-24.04 --cd /mnt/t/Mess/Carcassonne_BGA_bot --exec /opt/carcassonne-gpu/bin/python -m training.runner evaluate --checkpoint runs/quality-7/iteration-000006/model.keras --opponent-checkpoint runs/quality-7/iteration-000000/model.keras --pairs 4 --seed 2027 --simulations 24 --max-depth 12 --device cpu --workers 4 --report runs/quality-7/eval-6-vs-0.json
```

## Play on a live BGA table

The Chrome extension reads the visible English BGA interface and calls the local Python bridge for search and rules checks. Use a two-player standard base-game table with farmers, one tile per hand, and modern tile art.

1. In Chrome, open `chrome://extensions`, enable Developer mode, and choose **Load unpacked** for this workspace's `replay_recorder` folder. If the replay recorder is already installed, use **Reload** and refresh the BGA table.
2. From the repository root, start the bridge and leave it running during play. It loads iteration 200 and uses the saved 12-simulation configuration for decisions with multiple legal moves. The panel waits for the full result unless you click **Stop**.

   ```powershell
   .\.venv\Scripts\python.exe -m bga_live
   ```

3. Open an approved live Carcassonne table, click the extension's toolbar icon, and select the ruleset checkbox. If the starting seat is unavailable from the opening board or game log, select who played first.
4. On your turn, use **Preview** to check the recommendation. Use **Play one decision** to submit a tile placement or a meeple decision and verify the result. **Auto-play** repeats these steps until the game ends, verification pauses, or you click **Stop**. If it pauses after a submission, check the board and score before resuming.

The extension waits for BGA's next phase and 1.5 seconds of stability, with matching reads 250 ms apart. It compares available tile squares and meeple spots with the engine, checks the previewed rotation before confirming, and verifies settled scoring and the turn handoff. The final panel result shows both scores and the engine's winner. A table's live controls and timing should be checked with **Preview** and **Play one decision** before a full automatic game.

Run the local bridge and extension tests from the repository root. The HTML fixture exercises the supplied BGA controls in Chrome.

```powershell
.\.venv\Scripts\python.exe -m unittest bga_live.live_test
node --test replay_recorder/live-flow.test.mjs
.\.venv\Scripts\python.exe -m http.server 8877 --bind 127.0.0.1
```

While the fixture server is running, open `http://127.0.0.1:8877/replay_recorder/tests/live-dom.html` in Chrome and look for **PASS live BGA DOM fixture**.

## Record and verify a BGA replay

1. In Chrome, open `chrome://extensions`, enable Developer mode, and use **Load unpacked** to load this workspace's `replay_recorder` folder.
2. Open an approved two-player base-game replay with farmers in the English BGA interface. Click **Go back to first move** so that only the starting tile is on the board. Open **Carcassonne Replay Recorder** and click **Record replay**.
3. Keep the replay tab and panel open while the recorder uses BGA’s **Next move** button, the single triangle. If automatic stepping is unavailable, you can use that button yourself. The recorder marks the capture incomplete if it detects skipped moves.
4. Click **Download JSON** after the final score settles. Run the verifier from this workspace:

```powershell
.\.venv\Scripts\python.exe -m carcassonne.verify_replay 'C:\Users\you\Downloads\carcassonne-replay-123.json'
```

For parallel recordings, keep one replay active in each Chrome window. Open the recorder from its toolbar icon in each replay tab. Each panel shows its table number and downloads its own recording.

The export contains the visible board, physical tile IDs and rotations, scores, meeples, discard evidence, and native placement and meeple highlights where the replay exposes them. The verifier reports the first mismatch. Its coverage counts distinguish directly seen meeples, decisions identified by the log, and decisions inferred from the recorded outcome. It checks rotation-specific options only when the page exposes explicit rotation data. A partial recording can be checked up to its last completed captured turn and returns an incomplete status.

If a recording ends during scoring, pass a separate settled scoreboard snapshot from the same replay as `--final-snapshot`. The verifier checks the table number, move number, and board before using those scores.

The rules code comes from [TommyX12’s bundled simulator at commit `7047ad4`](https://github.com/TommyX12/carcassonne-alpha-zero/tree/7047ad4e0cb4c19bc1f319a390b8b20d7a21f354/carcassonne), derived from WingedSheep. The upstream MIT notices are in [carcassonne/LICENSE](carcassonne/LICENSE) and [LICENSE.TommyX12](LICENSE.TommyX12).
