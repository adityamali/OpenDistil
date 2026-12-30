"""Authenticated local HTTP access to the same runner exposed by the SDK."""

from collections.abc import Mapping
import hashlib
import hmac
import json
from pathlib import Path
import re
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field

from opendistil.control_plane.application import _json_document, inspect_run, run_scorecards
from opendistil.sdk import WorkflowError, WorkflowRunner


class PlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recipe: str = Field(min_length=1)


class RunRequest(PlanRequest):
    inputs: dict[str, str] = Field(default_factory=dict)


def create_app(
    runner: WorkflowRunner, *, recipes: Mapping[str, Path], inputs: Mapping[str, Path],
    run_root: Path, token: str,
) -> FastAPI:
    """Bind trusted local recipes and inputs to an authenticated service.

    Input values in requests are catalog IDs. The server owns filesystem paths.
    The caller supplies the same runner it would use directly through the SDK.
    """
    if not token:
        raise ValueError("A nonempty service token is required")
    recipe_paths = {name: Path(path).resolve(strict=True) for name, path in recipes.items()}
    input_paths = {name: Path(path).resolve(strict=True) for name, path in inputs.items()}
    root = Path(run_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    receipts = root / ".receipts"
    receipts.mkdir(exist_ok=True)
    app = FastAPI(title="OpenDistil", version="0.1.0a1", docs_url=None, redoc_url=None, openapi_url=None)
    bearer = HTTPBearer(auto_error=False)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, error):
        # Validation inputs/context can contain NaN or non-serializable objects.
        # Keep the wire error finite and avoid reflecting caller-supplied values.
        return JSONResponse(status_code=422, content={"detail": "Invalid request"})

    def authorized(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)):
        if credentials is None or not hmac.compare_digest(credentials.credentials.encode(), token.encode()):
            raise HTTPException(401, "Valid bearer credentials required", headers={"WWW-Authenticate": "Bearer"})

    def recipe_path(name: str) -> Path:
        if name not in recipe_paths:
            raise HTTPException(404, "Unknown recipe")
        return recipe_paths[name]

    def run_path(run_id: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{32}", run_id):
            raise HTTPException(404, "Unknown run")
        path = root / run_id
        if path.is_symlink():
            raise HTTPException(404, "Unknown run")
        if not path.is_dir():
            if (receipts / run_id).exists():
                raise HTTPException(409, "Run has no sealed manifest")
            raise HTTPException(404, "Unknown run")
        return path

    def manifest(run_id: str) -> tuple[Path, dict, str]:
        directory = run_path(run_id)
        path = directory / "manifest.json"
        if path.is_symlink() or not path.is_file():
            raise HTTPException(409, "Run has no sealed manifest")
        try:
            receipt_path = receipts / run_id
            if receipt_path.is_symlink() or not receipt_path.is_file():
                raise ValueError("Receipt is not a regular non-symlink file")
            receipt = _json_document(receipt_path.read_bytes())
            if receipt["status"] != "complete":
                raise ValueError("Incomplete run")
            expected = receipt["sha256"]
            if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
                raise ValueError("Invalid receipt anchor")
            document = inspect_run(directory, expected)
        except (WorkflowError, OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            raise HTTPException(409, "Run evidence verification failed") from error
        return directory, document, receipt["sha256"]

    @app.get("/plugins", dependencies=[Depends(authorized)])
    def plugins():
        return runner.plugins()

    @app.post("/plan", dependencies=[Depends(authorized)])
    def plan(request: PlanRequest):
        try:
            return runner.plan(recipe_path(request.recipe))
        except (WorkflowError, OSError, ImportError) as error:
            raise HTTPException(422, "Recipe validation failed") from error

    @app.post("/runs", dependencies=[Depends(authorized)])
    def run(request: RunRequest):
        recipe = recipe_path(request.recipe)
        if any(name not in input_paths for name in request.inputs.values()):
            raise HTTPException(422, "Unknown input catalog ID")
        bindings = {name: input_paths[source] for name, source in request.inputs.items()}
        run_id = uuid4().hex
        receipt_path = receipts / run_id
        receipt_path.write_text(json.dumps({"status": "running"}))
        try:
            result = runner.run(recipe, inputs=bindings, output=root / run_id)
        except Exception as error:
            receipt_path.write_text(json.dumps({"status": "failed"}))
            raise HTTPException(422, {"run_id": run_id, "error": "Workflow failed"}) from error
        receipt_path.write_text(json.dumps({
            "status": "complete", "sha256": hashlib.sha256(result.manifest.read_bytes()).hexdigest(),
        }))
        directory, document, expected = manifest(run_id)
        return {"run_id": run_id, "manifest": document,
                "outputs": {name: str(path.relative_to(directory)) for name, path in result.outputs.items()}}

    @app.get("/runs/{run_id}", dependencies=[Depends(authorized)])
    def show(run_id: str):
        _, document, _ = manifest(run_id)
        return document

    @app.get("/runs/{run_id}/scorecards", dependencies=[Depends(authorized)])
    def scorecards(run_id: str):
        directory, document, expected = manifest(run_id)
        try:
            return run_scorecards(directory, expected)
        except (WorkflowError, OSError, ValueError, KeyError, TypeError) as error:
            raise HTTPException(409, "Run evidence verification failed") from error

    @app.post("/runs/{run_id}/verify", dependencies=[Depends(authorized)])
    def verify(run_id: str):
        _, document, _ = manifest(run_id)
        return {"verified": True, "artifacts": len(document["artifacts"])}

    return app


def main() -> None:
    """Start the loopback service using a private server configuration."""
    import argparse
    import os
    import uvicorn

    from opendistil.sdk import local_workflows

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    app = create_app(
        local_workflows(config.get("profile", "image-cpu")),
        recipes={name: Path(path) for name, path in config["recipes"].items()},
        inputs={name: Path(path) for name, path in config["inputs"].items()},
        run_root=Path(config["run_root"]),
        token=os.environ.get("OPENDISTIL_SERVICE_TOKEN", ""),
    )
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
