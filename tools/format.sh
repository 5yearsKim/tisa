#!/usr/bin/env bash
set -euo pipefail

cd "${BUILD_WORKSPACE_DIRECTORY:-.}"

for tool in git git-clang-format clang-format; do
  if ! command -v "$tool" >/dev/null; then
    printf 'format: %s must be on PATH\n' "$tool" >&2
    exit 1
  fi
done

# git-clang-format can return 1 after successfully applying changes.
git-clang-format --force --style=Google --extensions=c,cc,cpp,cxx,h,hh,hpp,hxx HEAD ||
  [[ $? == 1 ]]

git ls-files --others --exclude-standard -z -- \
  '*.c' '*.cc' '*.cpp' '*.cxx' '*.h' '*.hh' '*.hpp' '*.hxx' |
  while IFS= read -r -d '' path; do
    if [[ -f "$path" && ! -L "$path" ]]; then
      clang-format -i --style=Google -- "$path"
    fi
  done
