<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: DeGrid home decision: server path vs operator template

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** done
**Priority:** medium
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Decide the DeGrid post-decode cleanup home: deterministic NumPy-level pixel math belongs in the server output path with no ComfyUI dependency; exact ComfyUI-DeGrid node semantics belong in an operator template plus class preflight (workflow_templates.rs:1-14 says templates are operator data under data_dir/comfy_workflows/templates.json; workflow_run.rs:12,341-373 does class preflight). Default-off flag lives in server config; probe-gating maps to existing probe_comfyui (external-tools/src/lib.rs:642), no new probe. Per ash-qkm-gaps-stage2-2026-12-04.md §4. Independent of QKM build order. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated

Superseded by TASK-ash-degrid-stage-home-decision (duplicate; kept ticket owns the work).
