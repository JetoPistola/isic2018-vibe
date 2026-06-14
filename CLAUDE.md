# Claude Workflow

These instructions apply when creating plans or modifying the repository.
They do not apply when reviewing plans or implementations.

## Workflow Activation

Non-trivial repository changes should be performed only via explicit invocation of the corresponding command.

Small mechanical changes may be implemented directly without a plan.

Do not create plans or modify repository files unless:

- the user explicitly invokes the corresponding command; or
- the user explicitly requests a direct mechanical change.

## Testing and Documentation

Plans should account for testing and documentation impact.

Tests are part of implementation when behavior, interfaces, or important assumptions change.

Documentation should describe the current state of the project, not historical implementation details.

`plans/current.md` is a working artifact and is not long-term project documentation.

When documentation is needed, prefer updating the relevant existing document over creating duplicate documentation.

## Shell Commands

- Prefer direct command invocations that can be permissioned individually.
- Avoid `bash -lc`, `&&`, `;`, shell loops, and `$()` unless necessary.
- Run commands separately rather than chaining them.
- Do not suppress errors with `2>/dev/null` unless explicitly requested.

## Human Control

- The human controls version history.
- Do not create commits, tags, branches, or releases unless explicitly requested.
- Do not perform irreversible actions without explicit approval.
