"""Watch an agent play in the terminal.

    python -m tetris.watch                              # random agent
    python -m tetris.watch --agent tetris.demo_agent:act   # a trivial demo, not a learner
    python -m tetris.watch --agent my_agent:act            # your agent: my_agent.py with act(obs) -> action 0..6
    python -m tetris.watch --agent training.agent:act     # a trained placement agent (see below)
    python -m tetris.watch --fps 60 --gravity 60

`obs` is the single-game observation of `tetris.Tetris` (dict: board, piece, current, next, speed).
An agent whose function has the attribute `placement = True` plays one piece at a time: it is called as `act(obs, mask)` when a
piece appears, returns a placement (rotation * 10 + column, `mask` says which are legal), and the viewer plays out the turns,
sidesteps and drop frame by frame, so you see the gravity the agent had to beat.
The agent module is imported from the current directory, so it can load saved weights in its own setup code.
Run this in a second terminal while training runs in the first. Stop with Ctrl-C.
"""
import argparse
import importlib
import sys
import time

import numpy as np
import tetris

COLORS = [51, 226, 129, 46, 196, 21, 208]  # I O T S Z J L, 256-colour codes


def frame(obs, score, lines, episode, best, frames):
    grid = np.where(obs["piece"] > 0, obs["piece"], obs["board"])
    rows = []
    for r in range(tetris.HEIGHT):
        row = "".join(f"\x1b[38;5;{COLORS[v - 1]}m██\x1b[0m" if v else " ." for v in grid[r])
        rows.append(f"  │{row}│")
    side = {
        1: f"   Next: {tetris.PIECE_NAMES[obs['next']]}",
        3: f"   Episode {episode}",
        4: f"   Score   {score}",
        5: f"   Best    {best}",
        6: f"   Lines   {lines}",
        7: f"   Speed   {1 / obs['speed']:.1f} frames/row",
        8: f"   Frame   {frames}",
    }
    out = [line + side.get(i, "") + "\x1b[K" for i, line in enumerate(rows)]
    out.append("  └" + "──" * tetris.WIDTH + "┘")
    return "\x1b[H" + "\n".join(out) + "\n"


def load_agent(spec):
    if spec is None:
        rng = np.random.default_rng(0)
        return lambda obs: int(rng.integers(0, tetris.NUM_ACTIONS))
    sys.path.insert(0, ".")
    module, _, func = spec.partition(":")
    if not func:
        sys.exit(f"--agent must look like module:function, for example tetris.demo_agent:act (got {spec!r})")
    try:
        mod = importlib.import_module(module)
    except ModuleNotFoundError as e:
        if e.name != module:
            raise
        sys.exit(
            f"Cannot find a Python module {module!r} (looked in the current directory).\n"
            f"The agent is a file with a function act(obs) -> action (0..6). Try: --agent tetris.demo_agent:act"
        )
    if not hasattr(mod, func):
        sys.exit(f"module {module!r} has no function called {func!r}")
    return getattr(mod, func)


def frame_agent(agent, game):
    """`agent` as a function obs -> frame action. A placement agent (see the top of this file) is asked once per piece; the turns,
    sidesteps and drop of the placement it chose are then handed out one frame at a time."""
    if not getattr(agent, "placement", False):
        return agent
    queue = []

    def act(obs):
        if not queue:
            plan = game.plan(int(agent(obs, game.placements())))
            if plan is None:
                sys.exit("the agent chose a placement that is not legal")
            queue.extend(plan)
        return queue.pop(0)

    return act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", help="module:function, called as function(obs) -> action")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fps", type=float, default=30, help="frames per second, 0 = as fast as possible")
    ap.add_argument("--gravity", type=int, default=30, help="frames per row at the start")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after this many frames (0 = never)")
    args = ap.parse_args()

    agent = load_agent(args.agent)
    game = tetris.Tetris(seed=args.seed, gravity_frames=args.gravity)
    obs = game.reset()
    act = frame_agent(agent, game)
    score = lines_total = episode = best = frames = 0
    sys.stdout.write("\x1b[2J")
    try:
        while not args.max_frames or frames < args.max_frames:
            obs, info = game.step(int(act(obs)))
            frames += 1
            score += info["score_delta"]
            lines_total += info["lines"]
            best = max(best, score)
            sys.stdout.write(frame(obs, score, lines_total, episode, best, frames))
            sys.stdout.flush()
            if info["done"]:
                episode += 1
                score = lines_total = 0
            if args.fps:
                time.sleep(1 / args.fps)
    except KeyboardInterrupt:
        pass
    print(f"\nframes {frames}, episodes finished {episode}, best score {best}")


if __name__ == "__main__":
    main()
