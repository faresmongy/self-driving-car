# Self-driving car with NEAT

A car that learns to drive a winding road by itself. There are no driving rules
and no training data: a population of small neural networks is scored on how far
it drives, and the networks that get furthest breed the next generation.

The simulation is drawn with Pygame. You see the road, the cars of the current
generation and, on the left, the network of the best car drawn as it is.

![A generation of cars at the start of the road](docs/screenshots/generation-001.png)

## What the project is

- `road.py` builds a road out of control points and a cubic spline, and keeps
  generating it upward as the car climbs, so the road never ends.
- `car.py` holds the car: its eight distance sensors, its physics and the
  commands a network gives it.
- `main.py` runs the generation loop: build a network per genome, drive every car
  frame by frame, score it, remove it when it dies, and hand the survivors to
  NEAT to reproduce.
- `NN.py`, `node.py` and `vec.py` draw the network of the best car on screen.
- `config.txt` holds the NEAT settings: population size, mutation rates, the
  fitness threshold and the network shape.

## NEAT in plain terms

NEAT stands for NeuroEvolution of Augmenting Topologies. It evolves neural
networks the way breeding evolves animals, and it also evolves the shape of the
network, not just the numbers inside it.

1. Start with a population of networks. Here they all start the same shape: nine
   inputs wired to four outputs, no hidden nodes, random weights.
2. Test each one on the task and give it a fitness score. Here the score is how
   far up the road the car got.
3. Keep the best, and breed the next generation from them: copy a parent, then
   mutate. A mutation can change a weight, add a connection, remove a
   connection, add a hidden node or remove one.
4. Two networks with very different shapes are hard to compare, so NEAT groups
   similar genomes into species and mostly breeds inside a species. That protects
   a new shape long enough to prove itself instead of being outbred immediately.
5. Repeat. Over generations the population drifts toward networks that drive
   well, and the shapes that work survive.

In this repository the settings that matter are in `config.txt`: `pop_size = 25`,
`fitness_threshold = 1000`, `feed_forward = True`, `initial_connection = full`
(so every input starts connected to every output), `node_add_prob = 0.2`,
`conn_add_prob = 0.3`, activation `tanh`, aggregation `sum`, `elitism = 2`,
`survival_threshold = 0.2` and `max_stagnation = 20`.

## What the network sees, and what it does

### Inputs, nine of them

Eight distance sensors and the car's own speed.

For each of eight directions, 45 degrees apart, the car casts a ray 200 pixels
long (`SENSOR_DISTANCE`) and finds where it crosses the road borders. The reading
is `1 - distance / 200`: 1 means a border is touching the car, 0 means nothing was
hit within 200 pixels. The ninth input is `vel / MAX_VEL`, the current speed as a
fraction of the top speed of 10.

The order the inputs are drawn in, in `NN.py`, is: `higher`, `top right`, `right`,
`bottom right`, `bottom`, `bottom left`, `left`, `Top left`, `speed`.

### Outputs, four of them

`Speed +`, `Brake`, `Left`, `Right`, each a tanh value between -1 and 1. A command
counts as on only when its output is above 0.5 (`ACTIVATION_TRESHOLD`) and larger
than its opposite: accelerate must beat brake, left must beat right.

### How a decision becomes movement

Every frame, `Car.move` turns the four outputs into physics:

- acceleration is `-0.1` (friction) by default, `+0.2` when accelerate is on, and
  `-1` when brake is on, so brake overrides accelerate
- steering turns the car 2 degrees per frame, left or right
- speed becomes `vel + acc`, clamped between 0 and `MAX_VEL` (10)
- the car then moves `vel` pixels along its heading:
  `x += vel * sin(rot)` and `y -= vel * cos(rot)`

So the network is not steering toward a target. It only ever decides, frame by
frame, whether to speed up, slow down or turn, and the shape of the road comes
back to it through the sensors.

```mermaid
flowchart LR
  A["8 sensor readings + speed"] --> B["network: 9 in, 4 out"]
  B --> C{"output > 0.5 and above its opposite?"}
  C -->|accelerate| D["acc = +0.2"]
  C -->|brake| E["acc = -1"]
  C -->|left or right| F["rot ± 2°"]
  D --> G["vel += acc, clamped to 0..10"]
  E --> G
  F --> H["x += vel·sin(rot), y -= vel·cos(rot)"]
  G --> H
  H --> I{"off the road, backwards, stopped, or 200 px behind the best car?"}
  I -->|yes| J["fitness -= 1, car removed"]
  I -->|no| K["fitness += 0.01 per pixel forward"]
```

## The network architecture

Nine inputs, four outputs, no hidden layer at the start, every input connected to
every output (36 connections), tanh activation. Evolution adds connections and
hidden nodes as the generations go on, so the winner of a run can have a
different shape from the one it started with.

```mermaid
graph LR
  subgraph IN["9 inputs"]
    i1["higher"]
    i2["top right"]
    i3["right"]
    i4["bottom right"]
    i5["bottom"]
    i6["bottom left"]
    i7["left"]
    i8["top left"]
    i9["speed"]
  end
  subgraph OUT["4 outputs"]
    o1["Speed +"]
    o2["Brake"]
    o3["Left"]
    o4["Right"]
  end
  i1 --> o1 & o2 & o3 & o4
  i2 --> o1 & o2 & o3 & o4
  i3 --> o1 & o2 & o3 & o4
  i4 --> o1 & o2 & o3 & o4
  i5 --> o1 & o2 & o3 & o4
  i6 --> o1 & o2 & o3 & o4
  i7 --> o1 & o2 & o3 & o4
  i8 --> o1 & o2 & o3 & o4
  i9 --> o1 & o2 & o3 & o4
```

## The fitness function

This is the whole of it, from `main.py`:

```python
ge[i].fitness += -(y - y_old)/100 + car.vel*SCORE_VEL_MULTIPLIER
```

and the penalty for a car that dies:

```python
ge[i].fitness -= 1
```

`y` grows downward on screen, so moving forward makes `y - y_old` negative and the
first term positive: 0.01 fitness per pixel driven forward. `SCORE_VEL_MULTIPLIER`
is `0.00` in `variables.py`, so the speed term adds nothing at all: the score is
distance only, not speed. A fitness of 100 is 10,000 pixels up the road in one
generation, and the threshold in `config.txt` (1000) is 100,000 pixels.

A car is removed, and loses that one point, when any of these happens, from the
same file:

```python
if t>10 and (car.detectCollision(road) or y > world.getBestCarPos()[1] + BAD_GENOME_TRESHOLD or y>y_old or car.vel < 0.1):
```

That is: it touches the road border, or falls 200 pixels behind the best car of
the generation, or moves backwards, or slows below 0.1. The first ten frames are
exempt, because the collision check reports a hit at the start.

## Training results

Real output from a run of this repository on the machine I had: one CPU, no
display, `scripts/headless_run.py --generations 400 --no-render --csv
docs/training-results.csv`. The run was stopped after 115 generations to fit the
time available, so these are 115 real generations, not 400. Every number below
comes from the run's own log; the full per-generation table is in
[docs/training-results.csv](docs/training-results.csv). Generation numbers are
the ones NEAT prints and the CSV keeps, starting at 0, so the run covered
generations 0 to 114.

| Generation | Best fitness | Mean fitness | Nodes | Connections |
| --- | --- | --- | --- | --- |
| 0 | 1.87 | 0.10 | 4 | 36 |
| 1 | 2.36 | 0.15 | 4 | 35 |
| 5 | 23.88 | 6.20 | 4 | 33 |
| 10 | 114.63 | 19.60 | 4 | 26 |
| 20 | 130.51 | 63.21 | 4 | 16 |
| 30 | 86.46 | 18.76 | 5 | 16 |
| 40 | 98.42 | 45.59 | 5 | 9 |
| 50 | 140.27 | 14.44 | 4 | 10 |
| 75 | 152.36 | 69.70 | 5 | 5 |
| 100 | 173.64 | 48.20 | 4 | 5 |
| 114 | 334.61 | 61.58 | 5 | 7 |

- **Best result of the run: fitness 436.34, at generation 69**, with 5 nodes and 7
  connections. That is 43,600 pixels of forward progress in one generation, about
  4,300 frames of driving.
- **Last generation: best 334.61, mean 61.58.** The best score is not monotonic:
  it climbs from 1.87 at generation 0 to a peak at 69, then moves between roughly
  100 and 350.
- **115 generations took 9.6 minutes** of generation time on one core with the
  drawing turned off, about 5 seconds a generation.
- **The fitness threshold of 1000 was not reached.** It is 100,000 pixels in one
  generation, about 2.3 times the best of this run. Reaching it needs a longer
  run than the one I could finish here; I did not complete one and I am not
  claiming a number for it.

Reading the table: the score is distance only, so the car is learning to stay on
the road for longer, and the mean shows the whole population improving rather
than one lucky genome. The noise is expected with 25 genomes: a generation whose
cars all die early scores low even if the population as a whole is better.

Two things this run does not show: it does not show a car finishing the road,
because the road has no end, and it does not show the threshold being reached.


## Install and run

Python 3.9 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

A Pygame window opens and the run goes on until you close it, until a car reaches
the fitness threshold, or after 20,000 generations. At 30 frames per second in a
window that is a long run: the threshold is not reached in a few minutes.

Two notes on running it as it is:

- `config.txt` needed one line that current `neat-python` (0.92) requires,
  `no_fitness_termination = False`. Without it the program stops at once with
  `Missing parameter: no_fitness_termination`.
- `main.py` draws every frame, which is most of the running time. For a long run
  without a screen there is `scripts/headless_run.py`, which uses SDL's dummy
  video driver, skips the frame rate sleep and can leave the drawing out:

```bash
python scripts/headless_run.py --generations 400 --no-render --csv results.csv
python scripts/headless_run.py --generations 60 --capture-dir docs/screenshots
```

`--no-render` only skips `draw_win`, which paints the window and changes nothing
about the physics, so the same run is much faster. `--capture-dir` saves real
frames of the simulation as PNG.

## The simulation running

![The simulation running: cars driving up the road with the best network drawn on the left](docs/screenshots/simulation.gif)

Ten seconds of a recorded run: the cars of a generation driving up the road, and
the network of the best car drawn on the left. The frames were saved from the
Pygame window by `scripts/headless_run.py` and put together at 10 frames a second.

## Tests

32 tests with pytest, from the repository root:

```bash
pip install -r requirements.txt pytest
pytest -q
```

They need no window: `conftest.py` points SDL at its dummy driver before pygame
starts. What they check:

- **The ray casting.** A wall 50 pixels ahead reads 50 in the sensor that faces
  it and 70.7 in the two diagonal sensors, moving the wall to 100 pixels moves
  every reading, and a ray that hits nothing keeps the full 200.
- **The inputs.** Eight distances normalised as `1 - d / 200`, and the speed
  appended as the ninth input, which is the line `main.py` adds.
- **The fitness.** 100 pixels forward is one point, driving backwards loses
  points, and the speed term adds nothing because `SCORE_VEL_MULTIPLIER` is zero.
- **The four kill rules.** Collision, 200 pixels behind the best car, moving
  backwards, and stopping, plus the ten-frame grace at the start of a generation.
- **The output to action mapping.** A command needs a value above 0.5 and larger
  than its opposite; exactly 0.5 does nothing, and a tie does nothing.
- **The physics.** Acceleration, friction, braking beating acceleration when it
  is the stronger output, both speed clamps, the 2 degree turn, and movement
  along the heading.
- **Collision.** A car in the middle of the road does not collide; a car sitting
  on the border does.

The rules the loop applies used to sit inline in `main.py`; they now live in
`rules.py`, which is the only change made for testing. The loop itself is not
unit tested: it needs a display and a whole population, and what it does is
apply those rules.

The workflow runs ruff, a compile check and these tests.

## Screenshots

Frames saved from `scripts/headless_run.py` with the drawing on, so they are the
same picture the window shows.

| Generation 1 | Generation 3 | Generation 6 |
| --- | --- | --- |
| ![Generation 1](docs/screenshots/generation-001.png) | ![Generation 3](docs/screenshots/generation-003.png) | ![Generation 6](docs/screenshots/generation-006.png) |

They come from a separate six-generation run with the drawing on
(`--generations 6 --capture-dir docs/screenshots`), because the 115-generation
run above skipped the drawing to go faster. In each frame the left side is the
network of the best car of that generation, with its nine inputs and four
outputs, and the road is drawn from the point of view of the best car.

## Technical decisions

- **NEAT rather than gradient descent.** There is no dataset and no labels here; the track scores each car, and the population improves by selection.
- **Nine inputs and four outputs.** Eight distance rays plus the car's own speed is enough to drive this track, and small enough that a generation runs in seconds.
- **Pygame for the simulation**, so training is something you can watch rather than a number in a terminal.
- **Fitness from distance and speed together**, because distance alone rewards a car that crawls to the finish.

## Limitations

- One road generator, one difficulty. The car learns the road it is given and the
  skill does not transfer to a road with sharper curves.
- Fitness counts distance only, so a fast car and a slow careful car that cover
  the same distance score the same.
- Nothing is saved. The population starts from scratch every run and the winning
  genome is not written to disk, so a run cannot be resumed or replayed.
- The run is not seeded, so two runs with the same settings end differently.
- The tests cover the rules and the pieces of physics the loop uses, not the
  generation loop itself, the road generator's spline output or the drawing.
- The `config.txt` values were chosen by hand; there is no script that searches
  for better ones.

## Licence

MIT; see [LICENSE](LICENSE).

## بالعربي

المشروع ده بيعلّم عربية تسوق لوحدها على طريق متعرّج من غير أي قواعد قيادة مكتوبة.
عندنا مجموعة من الشبكات العصبية (٢٥ شبكة في كل جيل)، كل شبكة بتشوف ٨ مسافات حوالين
العربية وسرعتها، وبتحرك العربية: تسريع، فرملة، شمال، يمين. اللي بيوصل بعيد
أكتر هو اللي بيكمّل للجيل اللي بعده، والشبكة بتتغيّر مع الأجيال (NEAT بيزوّد
وصلات وخلايا جديدة لو ده بيساعد).

النتيجة: أفضل عربية وصلت للياقة 436.34 بعد 115 جيل. مش محتاج تسيب
البرنامج شغال أيام: استخدم `scripts/headless_run.py` عشان تجرّب من غير شاشة.

## Contact

Fares Mongy · [fmongy9@gmail.com](mailto:fmongy9@gmail.com) · [LinkedIn](https://www.linkedin.com/in/fares-mongy-1ba705391)
