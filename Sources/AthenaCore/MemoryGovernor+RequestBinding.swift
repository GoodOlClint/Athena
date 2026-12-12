import Foundation

extension MemoryGovernor {
    /// Make `id` serve a request naming `requested`: wait for the slot's cold
    /// load (ADR 015) bound to the resolved model, then swap a warm slot to
    /// that model through admission. An omitted model swaps a warm slot to the
    /// module default only when `omittedIsDefault` (the module serves its
    /// default for an omitted model); otherwise the resident model serves it.
    /// Returns `.loading` when the cold-load budget elapses. `onSwap` runs with
    /// the resident ids before and after a real change.
    public nonisolated func bindForRequest(
        _ id: ModuleID, _ sel: any ModelSelectable, requested: String?,
        omittedIsDefault: Bool, within seconds: Double,
        onSwap: @Sendable (_ from: String?, _ to: String?) async -> Void = {
            _, _ in
        }
    ) async throws -> LoadStatus {
        let requested = requested?.isEmpty == true ? nil : requested
        let target = try await sel.selectColdLoadModel(requested)
        guard
            try await awaitLoad(id, model: target, within: seconds) == .loaded
        else { return .loading }
        guard let target, requested != nil || omittedIsDefault else {
            return .loaded
        }
        let before = await sel.residentModelId()
        try await gatedRebind(id, sel, to: target)
        let after = await sel.residentModelId()
        if before != after { await onSwap(before, after) }
        return .loaded
    }

    /// #206 — a warm swap admitted and reconciled like a cold load. ADR 029 —
    /// the swap loads weights, so it runs under the inference gate; admission
    /// stays outside it because its reclaim rung takes the gate.
    public nonisolated func gatedRebind(
        _ id: ModuleID, _ sel: any ModelSelectable, to target: String
    ) async throws {
        try await rebind(id, to: target) {
            try await InferenceGate.shared.withExclusiveExecution {
                try await sel.rebind(to: target)
            }
        }
    }
}
