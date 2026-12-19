# TASK: Ash-default flip gate — evidence checklist (closes by rows)

Status: proposed
Priority: P0
Epic: epic-ash-server-wiring
Owner: unassigned (named at filing, INTERVIEW Q20)
Acceptance: every row cites recorded sister-lane evidence (device x model
x quant, date, spread) or named refusal; sign-off per platform here.
Verification: this ticket is the record; child Verification lines +
bun run ci per OS leg. Links: DECISIONS §1.1/§5.2; PLAN-ash-default §3;
INTERVIEW Q20/Q21. Resources: D2 checkpoints + D4 8 GiB device.

## Gate rows (open at filing)

- [ ] Linux parity+dogfood: (d) KLD/agreement green; refusal diff reviewed.
- [ ] Sustained: 10-min decode rows on 8 GiB floor (M2); >=15 alternating
      samples, win > spread. Burst-only does not close.
- [ ] Build budget: delta measured at stage 1; llm-vulkan decision
      re-justified/reversed in writing (c step 0 outcome cited).
- [ ] Metrics live (e), drafted=0 visibility proven.
- [ ] Kill-switch rehearsed on flip build (f).
- [ ] Floor: 8 GiB rows + max-perf bypass exercised (D4 interface cited).
- [ ] Windows sign-off: winmac S1+S2 green. macOS: S3+S4 GO required;
      Mac-3 leaves rows open, macOS does not flip.

## Outcome

(pending — closed by evidence, per 12-18 §5 t5 precedent)

git issue: 850fe38
