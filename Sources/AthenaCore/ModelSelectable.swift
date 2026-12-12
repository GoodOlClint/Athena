import Foundation

/// Slot-level model selection (M41; ADR 026). Generalizes the M39 embedding
/// pattern across every module class: a single resident slot rebound on demand.
///
/// ADR 026 retired the `model_allowlist` table — the *selectable set* is now
/// **the model store classified by `ModelSupport` (ADR 021)**, so
/// `allowedModelIds()` is a live store scan of the module's modality rather
/// than a pushed-in operator list. A request that names a model absent from the
/// store (or of the wrong class) is a 400 (`modelNotAvailable`), never an
/// on-request download; an omitted `model` resolves by `ModelSelection`'s
/// ambiguity rule (configured default → sole store model → 400 `ambiguousModel`
/// when >1 with no default). One id is resident at a time — rebind unloads the
/// previous. The governor admits each load and rebind on the target model's own
/// estimate (`admissionEstimate(forModel:)`), not a fixed per-class number.
///
/// Concrete modules conform to this in addition to their typed inference
/// protocol; the server walks every module via the `any ModelSelectable`
/// existential to expose `/api/models/{load,unload,resident}`.
public protocol ModelSelectable: Actor {
    /// The module this slot belongs to.
    nonisolated var moduleID: ModuleID { get }
    /// Selectable model ids — the store dirs `ModelSupport` classifies as this
    /// module's modality (ADR 026). Live: reflects `pull`/`rm` without restart.
    func allowedModelIds() -> [String]
    /// Best-effort default id for display (configured default, or the sole
    /// store model, else ""). The request path resolves the real default via
    /// `ModelSelection` so an ambiguous omit-`model` surfaces a 400.
    func defaultModelId() -> String
    /// The id resident in the slot now, or nil when unloaded.
    func residentModelId() -> String?
    /// Rebind the slot to `id` (nil ⇒ resolve the default per ADR 026).
    /// Idempotent if `id` is already resident. Throws
    /// `AthenaError.modelNotAvailable` for an id absent from the store (400),
    /// `AthenaError.ambiguousModel` when `id` is nil and the store holds >1 of
    /// the class with no configured default (400), and
    /// `AthenaError.moduleLoadFailed` on a substrate failure.
    func rebind(to id: String?) async throws
    /// The model a load or rebind to `id` binds, and its admission estimate in
    /// bytes. `id == nil` ⇒ the next cold-load target. The default
    /// canonicalizes `id` by store identity (so an alias of the resident model
    /// is a no-op rebind), throws `modelNotAvailable` for an id outside
    /// `allowedModelIds()` (before admission can evict anything), falls back to
    /// the resident then the default id, and reports the static
    /// `memoryEstimate()`.
    func admissionEstimate(forModel id: String?) throws
        -> (model: String, bytes: Int)

    /// M62 — choose the model the NEXT governor cold-load will bind, WITHOUT
    /// loading now: the non-blocking cold-load path (`beginLoadIfNeeded`)
    /// drives the actual load under the governor's reservation, and a cold
    /// slot would otherwise always bind the DEFAULT — so a request for a
    /// non-default model on a just-restarted/evicted slot silently served
    /// the wrong model. Set the target here (before the load is kicked off)
    /// and the cold-load binds it directly. Validated against the allowlist
    /// so an unknown id throws `AthenaError.modelNotAvailable` (400) BEFORE a
    /// doomed multi-GB load starts; `nil`/empty clears the override so the
    /// cold-load uses the default. Returns the resolved id, which the caller
    /// passes to the governor so its load binds this choice even if another
    /// request restages the slot. Default no-op (returns `id`) for conformers
    /// whose slot can't swap.
    @discardableResult
    func selectColdLoadModel(_ id: String?) async throws -> String?
}

extension ModelSelectable {
    @discardableResult
    public func selectColdLoadModel(_ id: String?) async throws -> String? {
        id
    }
}

extension ModelSelectable {
    /// ADR 029 (#217) — call inside the inference gate, before any work: the
    /// slot must already hold `requested` (matched by store identity). A swap
    /// here would load weights without admission, so a mismatch throws the
    /// retryable `residentModelChanged` instead.
    public func requireResident(_ requested: String) throws {
        let target =
            allowedModelIds().canonicalByStoreIdentity(requested) ?? requested
        let resident = residentModelId()
        guard resident == target else {
            throw AthenaError.residentModelChanged(
                module: moduleID, requested: target, resident: resident)
        }
    }
}

extension ModelSelectable where Self: InferenceModule {
    public func admissionEstimate(forModel id: String?) throws
        -> (model: String, bytes: Int)
    {
        guard let id else {
            return (residentModelId() ?? defaultModelId(), memoryEstimate())
        }
        let allowed = allowedModelIds()
        guard let named = allowed.canonicalByStoreIdentity(id) else {
            throw AthenaError.modelNotAvailable(requested: id, available: allowed)
        }
        return (named, memoryEstimate())
    }
}
