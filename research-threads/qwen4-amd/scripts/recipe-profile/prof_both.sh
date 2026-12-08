#!/bin/bash
# prof_both.sh -- both arms back to back on the leased GPU: gpu-lease run -n 1 -- prof_both.sh (env of prof_arm.sh)
here=$(cd "$(dirname "$0")" && pwd)
"$here/prof_arm.sh" mtp0 0
"$here/prof_arm.sh" mtp3 3
