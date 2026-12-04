# Style Guide

## Python

For the Python DSL, use module filenames and dataclass names without a leading
underscore unless explicitly requested. Use `__init__.py` for package initialization.

## C++

Use `snake_case` for function names. Prefer verb phrases for actions, such as
`run_program` and `parse_instruction`. For boolean predicates, prefer names
that read as yes/no questions, such as `is_valid`, `has_output`, and `can_run`.

With `clang-format` and `git-clang-format` on PATH, run
`bazel run //:format` to apply Google-style formatting to C and C++ lines
changed since HEAD and to new C and C++ files.
