#!/bin/bash
# F16-012: whole baseline session under ONE flock hold; queues behind sibling crews.
exec 9>~/src/.gufo-sr-gpu.lock
flock 9
echo "resident_before: $(ps -p 3666125 -o pid= 2>/dev/null || echo MISSING)" > ~/src/gufo-f16-bench/baseline/state.txt
grep MemAvailable /proc/meminfo >> ~/src/gufo-f16-bench/baseline/state.txt
sha256sum ~/src/gufo-f16-verify/build/gpu-test/gufo ~/src/gufo-f16-p0/build/gpu-test/gufo >> ~/src/gufo-f16-bench/baseline/state.txt
cd ~/src/gufo-f16-bench/baseline && python3 run_baseline.py all
echo "resident_after: $(ps -p 3666125 -o pid= 2>/dev/null || echo MISSING)" >> ~/src/gufo-f16-bench/baseline/state.txt
grep MemAvailable /proc/meminfo >> ~/src/gufo-f16-bench/baseline/state.txt
echo SESSION_DONE >> ~/src/gufo-f16-bench/baseline/state.txt
