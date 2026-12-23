"""Run the simulation without a display, and optionally save frames of it.

The program itself draws a Pygame window and holds 30 frames per second, which
makes a long training run take hours and needs a screen. This script sets SDL's
dummy video driver, skips the frame-rate sleep and saves a few frames as PNG so
the same run can be done on a server or in CI.

    python scripts/headless_run.py --generations 200 --capture-dir docs/screenshots

Every frame is drawn exactly as main.py draws it, so a saved frame is a real
picture of that generation.
"""

import argparse
import csv
import os
import sys
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame  # noqa: E402  (after the SDL settings above)
import neat  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
import main as sim  # noqa: E402


class NoSleepClock:
    """pygame's clock sleeps to hold the frame rate; a headless run does not need it."""

    def tick(self, fps=0):
        return 0


state = {"path": None, "capture_at": 0, "frame": 0, "saved": [], "rec_dir": "", "rec_frames": 0, "rec_saved": 0}


def capture_on_update(*args, **kwargs):
    """pygame.display.update, replaced: it saves the frame instead of showing it."""
    state["frame"] += 1
    if state["path"] and state["frame"] >= state["capture_at"]:
        pygame.image.save(pygame.display.get_surface(), state["path"])
        print(f"  saved frame {state['frame']} to {state['path']}", flush=True)
        state["saved"].append(state["path"])
        state["path"] = None
    if state["rec_dir"] and state["rec_saved"] < state["rec_frames"]:
        frame_path = os.path.join(state["rec_dir"], f"frame-{state['rec_saved']:04d}.png")
        pygame.image.save(pygame.display.get_surface(), frame_path)
        state["rec_saved"] += 1
        if state["rec_saved"] == state["rec_frames"]:
            print(f"  recorded {state['rec_saved']} frames in {state['rec_dir']}", flush=True)
            state["rec_dir"] = ""


def parse_gens(text):
    return [int(part) for part in text.split(",") if part.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--capture-dir", default="", help="directory for PNG frames")
    parser.add_argument("--capture-gens", default="1,50,200", help="generations to photograph")
    parser.add_argument("--capture-at", type=int, default=60, help="frame of the generation to save")
    parser.add_argument("--csv", default="", help="write per-generation results here")
    parser.add_argument("--record-dir", default="", help="save every frame of one generation here")
    parser.add_argument("--record-generation", type=int, default=1)
    parser.add_argument("--record-frames", type=int, default=300)
    parser.add_argument("--quiet", action="store_true", help="hide NEAT's own report")
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="skip drawing every frame; the physics is the same, the run is much faster",
    )
    args = parser.parse_args()

    if args.capture_dir:
        os.makedirs(args.capture_dir, exist_ok=True)

    pygame.time.Clock = NoSleepClock
    pygame.display.update = capture_on_update
    if args.no_render:
        # draw_win only paints the window; leaving it out does not change the simulation.
        sim.draw_win = lambda cars, road, world, generation: None

    config = neat.config.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        os.path.join(REPO_ROOT, "config.txt"),
    )
    population = neat.Population(config)
    if not args.quiet:
        population.add_reporter(neat.StdOutReporter(True))
    stats = neat.StatisticsReporter()
    population.add_reporter(stats)

    capture_gens = set(parse_gens(args.capture_gens)) if args.capture_dir else set()
    rows = []
    started = time.time()

    def eval_genomes(genomes, cfg):
        generation = len(rows) + 1
        state["frame"] = 0
        if args.record_dir and generation == args.record_generation:
            os.makedirs(args.record_dir, exist_ok=True)
            state["rec_dir"] = args.record_dir
            state["rec_frames"] = args.record_frames
            state["rec_saved"] = 0
        if generation in capture_gens:
            state["path"] = os.path.join(args.capture_dir, f"generation-{generation:03d}.png")
            state["capture_at"] = args.capture_at
        gen_started = time.time()
        sim.main(genomes, cfg)
        best = max(genomes, key=lambda pair: pair[1].fitness)[1]
        fitnesses = [genome.fitness for _, genome in genomes]
        rows.append(
            {
                "generation": generation,
                "best_fitness": round(best.fitness, 2),
                "mean_fitness": round(sum(fitnesses) / len(fitnesses), 2),
                "frames": state["frame"],
                "nodes": len(best.nodes),
                "connections": len(best.connections),
                "seconds": round(time.time() - gen_started, 2),
            }
        )

    winner = population.run(eval_genomes, args.generations)
    elapsed = time.time() - started

    print("\n" + "=" * 64)
    print(f"generations run: {len(rows)}  in {elapsed/60:.1f} min")
    print(f"best fitness of the run: {winner.fitness:.2f}")
    print(f"fitness of the last generation: best {rows[-1]['best_fitness']}, mean {rows[-1]['mean_fitness']}")
    print(f"best genome: {len(winner.nodes)} nodes, {len(winner.connections)} connections")
    if state["saved"]:
        print("frames saved:", ", ".join(state["saved"]))
    if args.csv:
        with open(args.csv, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print("results written to", args.csv)


if __name__ == "__main__":
    main()
