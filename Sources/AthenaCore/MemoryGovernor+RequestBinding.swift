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

    /// Retries after the first attempt when an attempt throws
    /// `residentModelChanged`.
    public static let residentChangeRetries = 2

    /// ADR 029 (#217) — run `attempt`; when it throws `residentModelChanged`,
    /// run `rebind` (the request's governed bind) and try again, up to
    /// `retries` times. The last attempt's error propagates.
    public static func retryingResidentChange<T: Sendable>(
        retries: Int = residentChangeRetries,
        rebind: () async throws -> Void,
        _ attempt: () async throws -> T
    ) async throws -> T {
        var left = retries
        while true {
            do {
                return try await attempt()
            } catch AthenaError.residentModelChanged where left > 0 {
                left -= 1
                try await rebind()
                try Task.checkCancellation()
            }
        }
    }
}

/// #290 — one request's cold-load wait, per module: every `awaitLoad` in the
/// request (the first bind and the #217 retries) draws on one budget of the
/// configured wait instead of each getting its own.
public final class ColdLoadBudget: @unchecked Sendable {
    @TaskLocal public static var current: ColdLoadBudget?

    private let lock = NSLock()
    private var spent: [ModuleID: Double] = [:]

    public init() {}

    /// What is left of `seconds` for `id`; `seconds <= 0` (no wait) passes
    /// through unchanged.
    func remaining(_ id: ModuleID, of seconds: Double) -> Double {
        guard seconds > 0 else { return seconds }
        lock.lock()
        defer { lock.unlock() }
        return max(0, seconds - spent[id, default: 0])
    }

    func spend(_ id: ModuleID, _ seconds: Double) {
        lock.lock()
        defer { lock.unlock() }
        spent[id, default: 0] += seconds
    }
}
