"""OpenDistil local recipe command-line entry point."""

import argparse
import json
from pathlib import Path
import sys

from opendistil.sdk import QueryGenerator, SearchIndex, WORKFLOW_PROFILES, WorkflowError, bundled_recipe, local_workflows, inspect_run, run_scorecards


def _bindings(values: list[str]) -> dict[str, Path]:
    inputs = {}
    for value in values:
        name, separator, path = value.partition("=")
        if not separator or not name or not path or name in inputs:
            raise WorkflowError("Use a unique --input name=path for each external input")
        inputs[name] = Path(path)
    return inputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="opendistil", description=__doc__)
    parser.add_argument("--profile", choices=WORKFLOW_PROFILES, default="image-cpu",
                        help="Select the allowlisted stage registry and local dependency lock")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("plugins", help="List registered stages and their ports")
    generate = actions.add_parser("generate", help="Generate offline query completions from a neural model")
    generate.add_argument("--model", required=True, type=Path)
    generate.add_argument("--query", required=True)
    suggest = actions.add_parser("suggest", help="Rank five offline catalog suggestions")
    suggest.add_argument("--model", required=True, type=Path)
    suggest.add_argument("--catalog", required=True, type=Path)
    suggest.add_argument("--query", required=True)
    for name in ("show", "scorecards", "verify"):
        inspect = actions.add_parser(name)
        inspect.add_argument("--run", required=True, type=Path)
        inspect.add_argument("--manifest-sha256")
    plan = actions.add_parser("plan", help="Validate and resolve a recipe without running it")
    run = actions.add_parser("run", help="Execute a validated recipe in a new output directory")
    for action in (plan, run):
        recipe = action.add_mutually_exclusive_group(required=True)
        recipe.add_argument("--recipe", type=Path)
        recipe.add_argument("--example", metavar="NAME", help="Use optdigits-supervised, optdigits-kd search-kd (--profile search-cpu) or generate-kd (--profile generation-cpu)")
    run.add_argument("--input", action="append", default=[], metavar="NAME=PATH")
    run.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)

    try:
        runner = local_workflows(args.profile)
        if args.action in {"plan", "run"}:
            recipe_path = bundled_recipe(args.example) if args.example else args.recipe
        match args.action:
            case "show" | "verify":
                result = inspect_run(args.run, args.manifest_sha256)
            case "scorecards":
                result = run_scorecards(args.run, args.manifest_sha256)
            case "generate":
                result = QueryGenerator(args.model).suggest(args.query)
            case "suggest":
                result = SearchIndex(args.model, args.catalog).suggest(args.query)
            case "plugins":
                result = runner.plugins()
            case "plan":
                result = runner.plan(recipe_path)
            case "run":
                execution = runner.run(recipe_path, inputs=_bindings(args.input), output=args.output)
                result = {"manifest": str(execution.manifest),
                          "outputs": {name: str(path) for name, path in execution.outputs.items()}}
    except (WorkflowError, OSError, ImportError) as error:
        print(f"opendistil: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
