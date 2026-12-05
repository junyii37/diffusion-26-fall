import argparse
from pathlib import Path


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def main():
    parser = argparse.ArgumentParser(description="Two-conductance HH posterior experiment")
    commands = parser.add_subparsers(dest="command", required=True)
    sim = commands.add_parser("simulate", help="Generate shared training and held-out simulations")
    fit = commands.add_parser("train", help="Fit NPE, NPSE and an endpoint-distilled student")
    test = commands.add_parser("evaluate", help="Replay held-out observations and generate diagnostics")
    for sub in (sim, fit, test):
        sub.add_argument("--run", type=Path, default=Path("runs/pilot"))
        sub.add_argument("--seed", type=int, default=2026)
    sim.add_argument("--train-size", type=positive, default=2048)
    sim.add_argument("--test-size", type=positive, default=64)
    fit.add_argument("--epochs", type=positive, default=80)
    fit.add_argument("--teacher-steps", type=positive, default=32)
    fit.add_argument("--observation", choices=("full", "spikes"), default="full",
                     help="Condition on all seven voltage summaries or just the spike count")
    test.add_argument("--draws", type=positive, default=128)
    test.add_argument("--ppc-draws", type=positive, default=4)
    test.add_argument("--refinement-steps", type=positive, help="Additional NPSE ODE resolution check")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    if args.command == "simulate":
        from .data import generate
        generate(args.run, args.train_size, args.test_size, args.seed)
    else:
        import torch
        torch.set_num_threads(1)
        if args.command == "train":
            from .models import train
            train(args.run, args.epochs, args.teacher_steps, args.seed, args.observation)
        else:
            if args.draws < 8 or args.ppc_draws > args.draws:
                parser.error("need draws >= 8 and ppc-draws <= draws")
            from .evaluation import evaluate
            evaluate(args.run, args.draws, args.ppc_draws, args.seed, args.refinement_steps)


if __name__ == "__main__":
    main()
