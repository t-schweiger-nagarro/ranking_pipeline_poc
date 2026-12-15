# Running the mentor matching API locally

The workflows run in a worker process you start on your own machine; the runs
themselves execute against Mistral's hosted Workflows API. No managed
deployment and no deployment quota are needed — only a Mistral API key.

## 1. One-time setup

```bash
cd mentor-matching-api
bash tools/install.sh        # installs bun + python deps (or: uv sync --all-packages)
```

## 2. Configure `.env`

Edit the `.env` in the repository root:

```
MISTRAL_API_KEY=<your key from https://console.mistral.ai/api-keys>
DEPLOYMENT_NAME=mentor-matching-local
```

`DEPLOYMENT_NAME` is the name your worker registers under; pick anything, but
keep it stable so your client calls reach the same worker.

## 3. Start the worker

From the repository root:

```bash
mistral apps dev --filter worker
```

Leave it running. Wait for the log line `workflow discovery complete`, which
should list `structure_profile` and `match_mentors`. (If you prefer not to use
the Mistral CLI, `cd apps/worker && uv run --all-packages python -m
worker.entrypoints.worker` starts the same worker directly.)

## 4. Send test runs

In a second terminal, from `apps/worker/`:

```bash
# Full end-to-end demo: structures 1 mentee + 2 mentors, then matches them
uv run --all-packages python scripts/local_test.py demo

# One structure_profile run
uv run --all-packages python scripts/local_test.py structure --role mentee --text "I want to..."

# One match_mentors run from a JSON file
uv run --all-packages python scripts/local_test.py match --input match_input.json
```

`match_input.json` is a `MatchInput`: a structured `mentee`, a `mentors` list,
and optional `top_k` (default 5), `apply_constraints` (default true) and
`shortlist_size` (default 20):

```json
{
  "mentee": {
    "goals": ["career change"],
    "skills_wanted": ["stakeholder management"],
    "preferred_mentor_traits": ["has switched careers"],
    "explicit_constraints": ["prefers female mentor"],
    "language": ["de", "en"]
  },
  "mentors": [
    {
      "offers": ["product management"],
      "skills_offered": ["stakeholder management"],
      "experience_traits": ["switched from engineering"],
      "explicit_constraints": [],
      "language": ["de", "en"]
    }
  ]
}
```

## 5. Calling it from your web app

Your app's backend calls the same two workflows over the Workflows API with the
same API key. Both take exactly one JSON object (the models in
`apps/worker/src/worker/workflows/mentor_matching.py` are the schema):

- `POST /v1/workflows/structure_profile/executions` with
  `{"input": {"role": "mentee", "free_text": "...", "exclusion_list": [...]}, "deployment_name": "mentor-matching-local", "wait_for_result": true}`
- `POST /v1/workflows/match_mentors/executions` with a `MatchInput` as `input`

The response's `result` field carries the `StructureOutput` / `MatchOutput`
JSON. Or from Python, use `mistralai_capabilities.workflows.client.get_client()`
like `scripts/local_test.py` does.

## Notes

- `structure_profile`'s `exclusion_list` defaults to
  `["medical information", "psychological information", "personal information"]`;
  pass your own list per call to change what is filtered out.
- `explicit_constraints` are only hard filters, never part of similarity
  scoring; every filtered-out candidate comes back with a reason in
  `filtered_out`.
- The local worker only serves runs while it is up. Stop it with Ctrl+C.
