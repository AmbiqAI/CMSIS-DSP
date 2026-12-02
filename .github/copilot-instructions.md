# Instructions for Copilot in AmbiqAI/CMSIS-DSP

## Attribution

- Do not attribute work to Copilot or any AI tool. No `Co-authored-by:` trailer naming Copilot or
  `copilot-swe-agent`, no "Generated with" or "Created by Copilot" lines, and no mention of an assistant in
  commit messages, pull request titles or bodies, branch names, code comments or documentation.
- Do not add the "Original prompt" section or any other agent footer to a pull request body.

## Commits and branches

- One scoped commit per logical change, with an imperative subject in the style of `git log
  origin/ambiq/integration` (for example `Testing: ControllerPIDF32 suite for arm_pid_f32`). No empty
  "Initial plan" commit.
- Pull requests target `ambiq/integration`, never `main` (`main` tracks upstream ARM-software/CMSIS-DSP
  unchanged; see `AMBIQ_PATCHES.md`).
- Branch names: `<type>/<id>-<slug>`, type one of `feat`, `fix`, `bug`, `docs`, `ci`, `refactor`, `test`,
  `perf` (for example `test/G01-pid`, `fix/pid-init-q31`); drop `<id>-` when there is none.
