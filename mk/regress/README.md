# Landing a change (mk/regress)
Rule: the gates own prompts, timing and comparison. Engine code never grades itself.

1. Put the new fused piece behind an env switch whose off value is today's working path. Add one entry to
   `units.json` (`env: {VAR: [off, on]}`, `state: "off"`, a `probe` object that exists only when it is on).
2. Try it on the dev set first (cards, flock-queued):
   `mk/harness/tools/tt_run.sh --dev mk/regress/gate_tokens.py --units sinkop,NEW --dev-set dsv41/dumps/eval/logits_nofakequant.pt --cut 256 --json OUT`
   `--units`: `landed` (units.json state), `none`, or a list of units to turn on (all others off).
3. Set `"state": "on"` in units.json, commit (engine dirs and mk/regress must be clean), then run on the host:
   `python3 mk/regress/land.py`
   It runs lint, G0/G1 (`gate_layers.py`), G2/G3 (`gate_tokens.py` on golden/heldout_{code,prose_en,prose_zh,chat}, sha256 checked
   against MANIFEST.json) and G4 (`--sabotage weights|slots|routes`, each must FAIL G2 on 64 positions).
4. G2 limits: every set and the pool need top1_decisive >= 0.98 and kl_mean <= 0.05. Never loosen them.
5. G3 ratchet vs `best.json`: pass if median ms/token <= best x 1.074 (the 162/174 ms settle spread); it becomes the
   new best only if best / median > 1.074. The first green landing seeds best.json.
6. Results go to `results/<shortsha>_<utc>.json` (commit, units.json, golden hashes, metrics, output ids).
   land.py never commits or tags; it prints the `git tag` command to run on a pass.
7. Exit codes: 0 pass, 1 fail, 2 refused (dirty tree / bad golden), 75 infra (card run refused, not an attempt).
