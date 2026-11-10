# Working on this project

- This is the canonical project under `C:\PCAP`; `../ddos` and the ZIP files are historical copies.
- Use the local Python 3.11 environment through `scripts/run.ps1`, `scripts/test.ps1`, and
  `scripts/verify_base.ps1`. Repair it with `scripts/setup.ps1`. Do not install into system Python.
- Run tests with `powershell -ExecutionPolicy Bypass -File scripts/test.ps1`; the script supplies a
  local temporary directory because system pytest temp directories can have inaccessible ACLs.
- For runtime/config/model changes, run `scripts/verify_base.ps1` for all three real-data smoke
  pipelines plus cross-domain, combined-domain, and edge verification. Logs are under
  `artifacts/validation/`. `-SkipPipeline` only checks dependencies/tests/frozen model compatibility.
- Preserve `artifacts/runs/` when testing. For a new experiment, copy a config and assign a new
  `paths.run_dir`. Historical report numbers belong to the saved runs, not fresh smoke runs.
- Use training-only scaling for new extension experiments. Read the scientific protocol limitations
  in `docs/RUNBOOK.md` before changing evaluation or making new performance claims.
- Keep data, environments, and generated validation outputs out of Git. If dependencies change,
  update the Windows/Python 3.11 lock after testing and keep `environment.yml` aligned.
