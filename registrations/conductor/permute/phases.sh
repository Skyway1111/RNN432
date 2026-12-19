set -euo pipefail
M=.git/conductor/permute
sha256sum -c "$M/source.sha"
k=$1
"$SCIENCE" -u "$M/collect.py" "$k" 0 2 >"$M/$k.0" 2>&1 & a=$!
"$SCIENCE" -u "$M/collect.py" "$k" 1 2 >"$M/$k.1" 2>&1 & b=$!
result=0
wait "$a" || result=$?
wait "$b" || result=$?
if [ "$result" != 0 ]; then tail -n14 "$M/$k.0" "$M/$k.1"; exit "$result"; fi
"$SCIENCE" -u "$M/collect.py" digest "$k"
