# Company HR policies (sample)

Sample documents written for the Dalil demo. The five policies in `policies/` describe an invented company, not a real employer, and are released with the code under Apache 2.0.

This knowledge base shows Dalil keeping itself current. `profile.json` names one source, the `policies/` folder, and nothing else is committed: Dalil builds the manifest, page text, passages and vectors under `build/kb/hr-sample/` the first time it is loaded, and updates them when a file in the folder is added, changed or removed.

- `scenarios.json`: seven questions, six answered from the policies and one outside them that is declined. `uv run python scripts/run_scenarios.py kb/hr-sample/scenarios.json --kb hr-sample`
- `update-scenario.json`: one number in the annual leave policy changes while Dalil runs, on a copy under `build/`. `uv run python scripts/run_update_scenario.py`
