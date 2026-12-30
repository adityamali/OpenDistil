# Local operator service

Install the optional service dependencies with `uv sync --locked --extra image-cpu --extra service`. Prepare a private JSON configuration with absolute paths for `recipes`, `inputs` and `run_root`. The profile defaults to `image-cpu`.

```json
{
  "recipes": {"kd": "/path/to/recipes/optdigits_workflow_kd.toml"},
  "inputs": {"digits": "/path/to/optdigits"},
  "run_root": "/path/to/private/runs"
}
```

Set `OPENDISTIL_SERVICE_TOKEN` in the local environment, then start the server.

```sh
python -m opendistil.control_plane.http --config /path/to/service.json --port 8000
```

All API requests require `Authorization: Bearer TOKEN`. The launch command binds to loopback. Recipe and input IDs select server-configured paths. Run requests allocate a fresh run directory. Plugins execute as trusted local Python and have the operator's filesystem permissions.

| Method | Route | Request or result |
|---|---|---|
| GET | /plugins | Registered stages |
| POST | /plan | `{"recipe":"kd"}` |
| POST | /runs | `{"recipe":"kd","inputs":{"dataset":"digits"}}` |
| GET | /runs/{run_id} | Verified sealed manifest |
| GET | /runs/{run_id}/scorecards | Verified evaluation reports |
| POST | /runs/{run_id}/verify | Evidence verification result |

Jobs execute synchronously in process. Concurrent requests use distinct run directories and share the configured runner. Memory and CPU are shared, so operators should bound request concurrency to available compute. A server receipt outside each run directory anchors the completed manifest digest. Failed requests return a run ID when execution was attempted, with incomplete output preserved for diagnosis. Missing runs return 404 and incomplete or changed evidence returns 409. Validation failures return 422. Documentation endpoints are disabled.

The SDK exposes the same run inspection and report functions through `inspect_run(path, expected_sha256=None)` and `run_scorecards(path, expected_sha256=None)`. The CLI exposes `show`, `scorecards` and `verify`, each taking `--run PATH` and an optional trusted `--manifest-sha256 HASH`. An expected manifest hash anchors local inspection to previously approved evidence. The HTTP service supplies this hash from its receipt.

The runner used by `create_app` is the same `WorkflowRunner` returned by `local_workflows()`. Recipe validation and model execution follow the existing SDK and CLI path.

Request validation errors return a bounded 422 response without echoing request values. A known failed or running receipt returns 409 even if preflight stopped before a run directory was created. Unknown run IDs return 404. Completed receipts require a regular, non-symlink file and a valid SHA-256 anchor; missing, null or malformed anchors fail verification with 409.
