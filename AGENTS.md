# Repository guidance

- Commit each completed repository change before handing it back. Use one commit per coherent change and write a short, imperative subject that describes what changed.
- Review the working tree and staged diff, run the checks relevant to the change, and stage files explicitly. Preserve unrelated edits and keep generated runs, videos, checkpoints, and local environments out of commits.
- Keep commits local unless asked to push. Preserve existing history unless asked to rewrite it.
- Run the test suite with `uv run pytest`. Keep MuJoCo training headless and confine rendering to evaluation and saved-policy playback.
