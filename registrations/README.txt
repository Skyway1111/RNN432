Original registrations and measurements behind the conductor's analyses.

plans.tsv maps 19 saved plans to their ledger entries. Other plans live directly
in the ledger. Run python -m az.swarm event N from the repository root.
sources.tsv resolves paths in 14 source manifests. events.tsv resolves source
and output file digests recorded inline. Entries 845 and 890 hold different
versions of response.py. Entries 1188 and 1189 bracket a seed correction.

After extracting this directory with git archive, run inside it
  sha256sum --check --quiet SHA256SUMS
  "$SCIENCE" verify.py | diff -u seals.tsv -
The second command recomputes 57 digests in acquisition order. Columns give
study, phase or array, SHA-256 and file count. Some files supply several arrays.
Look up any digest with python -m az.swarm search DIGEST from the main checkout.

For the position experiments, start at the repository root with SCIENCE set.
Set saved to the absolute path of this extracted registrations directory.
  PYTHONPATH="$PWD" "$SCIENCE" "$saved/conductor/position_score.py" held | diff -u "$saved/conductor/rhythm/score.txt" -
  PYTHONPATH="$PWD" "$SCIENCE" "$saved/conductor/spin_score.py" held | diff -u "$saved/conductor/rhythm/rotate/score.txt" -
Use research/evidence.md in the main checkout for maintained analyses and replays.
