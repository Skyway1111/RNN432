#!/bin/sh
# Score saved results. gift.py and shortcut.py race again on a GPU with cupy-cuda12x[ctk] 14.3.
# census/ holds the scripts that measured the 4,096 lives, with scratch paths under /tmp/lh.
set -eu
d=$(dirname "$0")
echo "## Give each network a unit"; "$SCIENCE" "$d/gifted.py" "$d/data/gift.npz"
echo; echo "## Make single values a better or worse clue early"; "$SCIENCE" "$d/shortcutscore.py" "$d/data/shortcut.npz"
echo; echo "## Exploratory census"; "$SCIENCE" "$d/explore.py" "$d/data"
