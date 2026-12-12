# ADR 023 — governor memory-accounting truthfulness + serve-path cache bound

**Status:** Accepted (M79) — **ALL SLICES SHIPPED.** **Amended 2026-09-24 (#206): rebind admission + reconcile, per-model estimates, LLM KV headroom, 400 for a model that can never fit — see the amendment at the end.** **Amended 2026-12-10 (#281): a rebind settles on the model the module reports resident afterwards (three outcomes); a rebind to the resident id returns before admission and without the gate; an embeddings request that omits `model` swaps to the default through admission; the LLM estimate has a 4 GiB floor when no weights are readable. Revised in place in the 2026-09-24 amendment (items 1 and 2, and its Not-covered note).** **Amended 2026-12-12 (#217): no module re-binds inside the inference gate any more; a slot that holds the wrong model throws a retryable sentinel and the server re-binds through admission (ADR 029, 2026-12-12 amendment). The Not-covered note of the 2026-09-24 amendment is revised in place.** **G1 (bound the serve cache) v0.10.191** (commit `0d2338f`); **G3 (measured per-tenant footprint) v0.10.192** (commit `193fca1`); **G2 (reconcile admission against the real footprint) v0.10.209–211** (M82): the MLX-free admission seam (`committed = phys_footprint − reclaimable cache`, denominator `max(committed, reserved)`) is unit-pinned in `GovernorMemory`; `MemoryGovernor.makeRoom` gates on it (reclaim-then-evict ladder), `snapshot().freeBytes` reports `budget − max(committed, reserved)`, and `/healthz` surfaces `admissionMode`. Default-ON behind the `governor_admission_mode` (`footprint`|`estimate`) revert knob. See `docs/governor-truth-plan.md`. Realizes the long-deferred "**next milestone = governor accounting truthfulness**" from ADR 011 and the standing *heartbeat-RSS-undercounts-GPU* finding. Motivated by a field observation: after heavy overnight use the daemon's `phys_footprint` sat at **96.2 GiB** (= the full governor budget; Activity Monitor confirmed) while the governor believed only **~40 GiB** was resident.

## Context

The daemon's real footprint and the governor's view of it diverge badly. From a live `/healthz` (128 GB machine, 96 GiB budget):

| Number | Value | What it is |
|---|---|---|
| `phys_footprint` | **96.2 GiB** | what the OS / Activity Monitor sees (peaked 100 GB) |
| `mlxActiveBytes` | 16.9 GiB | MLX live working set ≈ the resident model weights |
| `mlxCacheBytes` | **79.1 GiB** | MLX buffer cache — freed buffers retained, **reclaimable** |
| governor `residentBytes` | 39.6 GiB | sum of per-model **estimates** |

Three distinct problems, one root cause — **the governor accounts by per-model estimates and is blind to the actual MLX allocator state:**

1. **The cache is ungoverned and grows to the whole budget.** `mlxActiveBytes + mlxCacheBytes == 96 GiB` exactly: MLX's allocator has filled the entire budget, 79 GiB of it reclaimable cache. The serve path sets **no** `MLX.Memory.cacheLimit` (the `convert` path caps it at 256 MB; serving runs with MLX's high default), so the cache retains the peak working set indefinitely. The per-256-token `clearCache()` in the decode loops bounds growth *during* a decode but nothing bounds it across mixed operations.
2. **Admission overcommits.** The governor's `freeBytes` is `budget − residentBytes` (≈ 56 GiB free by its math) while the true footprint is 96 GiB and **peaked at 100 GiB — over the budget**. The cache is invisible to admission, so the governor can admit work the box can't actually fit — the mechanism behind tight-memory episodes and a plausible contributor to the prior suspected GPU/Metal wedge.
3. **Per-model numbers are estimates, not measurements.** `residentBytes` is a conservative pre-load guess (e.g. the LLM's 37.7 GiB estimate vs ~15 GiB actual on-disk weights), so `athena ps`/healthz misreport per-tenant cost.

This is not a leak — the 79 GiB is reclaimable cache, bounded by the budget. It is an **accounting + control** gap: the governor neither *sees* nor *bounds* the real allocator footprint.

## Decision

Make the governor's view of memory **true**, and **bound** the serve-path cache. Three changes, smallest-blast-radius first:

1. **Bound the serve-path MLX buffer cache (control).** Set a configurable `MLX.Memory.cacheLimit` for the serve process (new `mlx_cache_limit_bytes`; default a sensible fraction of the budget, e.g. ~⅓, not the convert path's aggressive 256 MB which would hurt decode throughput). The cache stays large enough to avoid alloc/free churn but can no longer grow to fill the entire budget. Reuses the existing `MLX.Memory.cacheLimit` seam `convert` already uses — no new mechanism.

2. **Reconcile admission against the real allocator (truth).** The governor's live-footprint probe counts **`phys_footprint` minus the reclaimable MLX buffer cache** — i.e. `committed = phys_footprint − mlxCacheBytes`, the genuinely-pinned memory (MLX active + mmap'd weight pages), with the cache treated as headroom-available-on-pressure (reclaim it before evicting) — instead of trusting per-model estimates alone, so `freeBytes` reflects what the box can actually fit and admission stops overcommitting. The decision logic (what counts toward the ceiling, how the cache's reclaimability is treated) stays MLX-free and unit-pinned (ADR 008/009); only the probe reads the MLX/OS counters. **(Corrected: the denominator is `phys_footprint`, NOT `MLX.Memory.activeMemory` — `activeMemory` misses the file-backed mmap'd weights and would re-introduce the M5.5 order-of-magnitude undercount. See the 2026-06-19 amendment below for the full rationale.)**

3. **Measure per-model footprint at load (visibility).** Snapshot `MLX.Memory.activeMemory` before/after each module load; the delta is that tenant's **measured** resident bytes, replacing the pre-load estimate in `athena ps`/healthz/the governor. Cheap, additive, and immediately makes the reported per-tenant numbers honest.

### Honesty boundary (binding)

**Per-tenant attribution of the reclaimable cache is out of scope — it is gated by MLX, not by us.** MLX's buffer cache is a single global pool with no per-allocation tenant tags; nothing can attribute "these 79 GiB of freed buffers belong to the LLM vs. transcription." This ADR makes the governor **count** and **bound** the cache (a single global number), and measures **active** per-tenant bytes — it does **not** claim per-tenant cache attribution. The cache is fungible and reclaimable, so that attribution is also low-value.

### Rejected / deferred

- **Lower the budget as the only fix** — rejected; treats the symptom. A smaller budget still fills with ungoverned cache; the accounting stays untrue. (Budget tuning remains available to the operator, orthogonally.)
- **A custom Metal allocator / per-tenant memory pools** — rejected; a large re-architecture for marginal gain over bounding + counting the existing cache.
- **Per-tenant cache tagging** — not feasible (MLX global pool); see the honesty boundary.
- **Auto-`clearCache()` on idle** — deferred; a periodic idle flush is a possible follow-up, but bounding `cacheLimit` is the cleaner primary lever.

## Consequences

- `phys_footprint` tracks the active working set far more closely; the cache can no longer silently grow to the whole budget, and peak stops exceeding budget.
- Admission becomes truthful — the governor stops admitting work that overcommits physical memory, reducing the tight-memory / wedge risk.
- `athena ps`/healthz report **measured** per-tenant footprint, not estimates; the active/cache split is already surfaced (M60.1) and stays.
- The thesis (ADR 011: the unified governor is the moat) gets the truthful accounting it was always supposed to have — the governor finally governs the *real* Metal footprint, not an estimate of it.

### Validation

- MLX-free decision logic (admission against measured footprint, cache-as- headroom treatment) → unit tests (ADR 008/009).
- A gated soak: drive mixed LLM + transcription + diarization + video load and assert `phys_footprint` plateaus **below budget** with the cache bounded, and that `mlxCacheBytes` is not monotonically climbing (the existing leak signal noted in `AthenaServer.swift`).
- Regression: per-model measured bytes are within a tolerance of on-disk weight size for the resident models.

## Amendment (2026-06-19) — the probe is `phys_footprint`, NOT `activeMemory`

Review surfaced a conflict between fixes #2/#3 as first drafted and the standing **M5.5** decision ([Load.swift:459-471](../../Sources/athena/Commands/Load.swift#L459)). M5.5 deliberately reconciles against **process RSS, not `MLX.Memory.activeMemory`**, because `activeMemory` sees only the MLX allocator pool and **misses file-backed mmaps from the HF cache** (the embedder / whisper / diarizer / speaker weights load that way): on a 4B embedder the `activeMemory` delta is ~120 MB while the process holds ~8 GB. Metering admission against `activeMemory` would therefore *re-introduce* the order-of-magnitude undercount M5.5 fixed. Fixes #2 and #3 are corrected:

- **The truth probe is `phys_footprint`** (`ProcessMemory.sample().physFootprint`, already used by `relievePromptCachePressureIfNeeded`, M60.6), **not** `activeMemory`. `phys_footprint` is the OS-level number the budget was derived from (the 96.2 GiB) and captures **all three** components — MLX active + MLX cache + resident mmap'd weight pages. The MLX counters `activeMemory`/`cacheMemory` are read **only** to split the footprint for reporting and to size the reclaimable headroom (below), never as the admission denominator.

- **Admission excludes the reclaimable cache** (the concrete rule for #2's "bounded view of the cache as headroom"): define `committed = phys_footprint − mlxCacheBytes` (≈ MLX active + mmap'd weights = the genuinely pinned memory); `freeBytes = budget − committed`. On admission pressure (`committed + estimate > budget`) the governor **`clearCache()` first to actually reclaim**, re-probes, and only then evicts/rejects. This avoids both failure modes — over-commit (ignoring the cache) and over-conservatism (counting reclaimable cache as pinned). Fix #1's `mlx_cache_limit_bytes` keeps `mlxCacheBytes` small so this correction term stays bounded.

- **#3 measures via the `phys_footprint` (RSS) delta at load, not the `activeMemory` delta** — same M5.5 reason. This is largely what `reconcile` already does (`memoryProbe` before/after = an RSS delta); the #3 increment is (a) switching that probe to `phys_footprint` for consistency, (b) surfacing the reconciled per-tenant number in `athena ps`/healthz, and (c) a **warmup caveat**: mmap'd weights fault in lazily, so a pre-first-decode delta under-reads until the model runs — take the measured number after a warmup forward, or accept it as a lower bound the running reconcile tightens.

Net: the moat-defining change is **#1 (bound the cache)** plus **#2 (meter `committed = phys_footprint − reclaimable cache`)**; **#3 is mostly already present** (reconcile) plus per-tenant surfacing. M5.5's RSS-over-`activeMemory` instinct was right; this ADR upgrades RSS → `phys_footprint` (its strictly-more-complete sibling), it does **not** revert to `activeMemory`. The honesty boundary and rejected alternatives are unchanged.

Plan + slices to follow on approval (separate `docs/governor-truth-plan.md`).

## Amendment (2026-09-24) — rebinds, per-model estimates, and KV headroom (#206)

G2 and G3 as shipped assumed every load went through `performLoad`. They did not cover three paths, and a field daemon crossed its budget through all three (#206: `phys_footprint` 103.3 GB and 110.8 GB against a 103.08 GB budget).

- **Rebinds bypassed the governor.** A warm swap (`loaded → loaded`, another model) never reached admission or reconcile, so a slot admitted for a small model could load a large one unchecked, and `residentBytes` kept the first load's number. Measured on a 30 GB budget: with an 8 GB embedder resident, a rebind to a 24.6 GB model took `phys_footprint` to 33.3 GB and evicted nothing, while `residentBytes` still read 24.9 GB.
- **Estimates were per module class, not per model.** The LLM estimate was the largest LLM in the store, fixed at startup. The learned footprint was keyed by module alone. The store maximum refused a 3.4 GB model on a budget that held a larger model in the store (503, requested 36.6 GB). The first load's learned number admitted every later model.
- **Weights that fit, with no room for their KV, cross on the first long prompt.** A single 24.6 GB model admitted against 30 GB reached `phys_footprint` 30.95 GB (MLX active 30.05 GB, cache 0.63 GB) on a 23k-token prompt. The overshoot is KV and prefill activations, not the reclaimable cache.

Decision:

1. `MemoryGovernor.rebind(_:to:perform:)` admits a warm swap in place of the old reservation (the new model's estimate minus the old model's bytes). While the swap runs it holds `max(old, new)`, because either model may be resident until it finishes. It then settles on whatever model the module reports resident afterwards, whether the swap returned or threw: a new model (normally the target) is reconciled to the module's post-swap self-report under that model id (#231). The process-wide probe delta cannot attribute a swap, because the old model's buffers go to the MLX cache inside the same window. A swap that leaves the old model resident restores the old reservation. One that leaves the slot empty releases it. Rebinds of one slot run one at a time; a rebind to the id already resident returns before the admission estimate. The server's rebinds (`auditedRebind`, `POST /api/models/load`) go through it. Admission stays outside the ADR 029 gate, because the cache-reclaim rung takes the gate itself. The swap runs inside the gate. A load or swap that evicted tenants waits for their teardown before allocating, with its own reservation already recorded.
2. Admission estimates the requested model: `ModelSelectable.admissionEstimate(forModel:)` returns the target's on-disk safetensors bytes (LLM and text-embedding). When the LLM has no readable weights, its estimate is a 4 GiB floor (`MLXLLMModule.fallbackEstimateBytes`), so admission fails closed instead of admitting a 0-byte estimate (operator ruling 2026-12-10, ADR 011). The learned footprint is keyed by `(module, model)`. The LLM's `residentBytes` is the loaded parameter bytes, not a startup constant.
3. While the LLM is resident, admission keeps one request's KV headroom free: `promptCacheCapBytes`, the per-request KV bound the LLM already enforces at preflight. This applies to the LLM's own load and rebind and to any co-tenant load. It rides the G2 revert switch: `governor_admission_mode = "estimate"` turns it off.
4. A model that can never fit is refused before any load with `400 model_exceeds_memory_budget`: its weights exceed the budget, or for the LLM, its weights plus the KV headroom do. A load that cannot fit now because of resident tenants is still `503 memory_budget_exceeded`.

Not covered: prefill activations beyond the KV cap (bounded by the ADR 030 prompt ceiling, not reserved here); the MLX cache filling toward `memoryLimit` (reclaimable, excluded from `committed` by G2); a paired MTP drafter on the target's first load (its bytes join the self-report and so the learned footprint, but not the first on-disk estimate). Module-internal rebinds inside the gate are gone (#217): a module whose slot holds another model than the request named throws `residentModelChanged` before any work, and the server re-binds through admission and retries (ADR 029, 2026-12-12 amendment). The KV headroom refuses LLMs whose weights exceed `budget − prompt_cache_cap_bytes`, which on the default sizing (budget 0.75 × RAM, cap budget/4) is about 0.56 × RAM (about 27 GB on a 48 GB machine). An operator who wants such a model lowers `prompt_cache_cap_bytes` (this also caps the prompt length) or sets `governor_admission_mode = "estimate"`.
