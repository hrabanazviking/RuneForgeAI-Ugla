# Serve-vs-bench parity harness (F16-008)

Purpose: the streamed-tg gap class (closed campaign item 3 -- serve
decode crawling far below bench because the two paths were compared
at unmatched depths, over a decode kernel with a 2-position KV load
window) must be detectable BY CONSTRUCTION, not by accident. This
harness runs one prompt set through both paths of the same binary
and model at matched depth and diffs them.

- `serve_parity.py` -- the harness (Python 3, stdlib only). Bench path:
  `gufo prompt` in-process. Serve path: a side instance of
  `gufo serve llm` driven over streamed HTTP. Every row states depth,
  prompt construction, generation length, and warm/cold state
  (F16-004 protocol). Rows with a >5% tg delta, a byte mismatch, or a
  depth mismatch are reported as NAMED ROWS; nothing is averaged away.
  The output JSON includes a byte-identity check (sha256 of the
  generated text from each path) for every row. Thinking is pinned
  OFF on both paths: a thinking model streams reasoning in a
  separate SSE field (`delta.reasoning_content`) and can spend the
  whole token budget there, leaving the content stream empty while
  the in-process path shows final text -- an unmatched construction,
  not a parity signal. Any reasoning emitted despite think-off is
  captured and reported as a named row.
- `run_parity.sh` -- flock-guarded runner: holds
  `~/src/.gufo-sr-gpu.lock`, verifies the resident supervisor pid
  before and after, and prints MemAvailable. Side instances only;
  the resident is never touched.

Example (control fixture: Gemma 4 26B-A4B Q8_0 via the gemma4
extension build, as in F16-002):

```sh
tools/serving/parity/run_parity.sh \
  ~/src/gufo-item11/build/gpu-test/gufo \
  /home/volmarr/models/gufo/gemma-4-26B-A4B-it-heretic.Q8_0.gguf \
  ~/src/gufo-f16-bench/parity/run1 \
  /home/volmarr/src/gemma4-ext-item11 18711
```
