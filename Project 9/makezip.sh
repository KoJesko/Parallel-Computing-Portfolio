#!/usr/bin/env bash
# makezip.sh - package source, scripts, README and results for submission
# (uses zip if installed, otherwise bsdtar, which writes the same zip format)
set -u
cd "$(dirname "$0")" || exit 1
name="Project 9 - Ari Kotler"
dir=$(basename "$(pwd)")
rm -f "$name.zip"
excl=("$dir/bin/*" "$dir/textbook/bin/*" "$dir/textbook/exercises/bin/*" "$dir/$name.zip"
      "*.sqlite" "*.nsys-rep" "*/LISTFILE.TXT" "*/__pycache__/*" "$dir/textbook/cstar_exercises/work/*.h")
cd ..
if command -v zip >/dev/null 2>&1; then
  zip -q -r "$dir/$name.zip" "$dir" -x "${excl[@]}"
else
  args=(); for e in "${excl[@]}"; do args+=(--exclude "$e"); done
  bsdtar -a -cf "$dir/$name.zip" "${args[@]}" "$dir"
fi
echo "$(pwd)/$dir/$name.zip"
