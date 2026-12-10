import AthenaCore
import Foundation

/// Per-generation progress shared by the serve path and the decode loops
/// (via the `DecodeProgress.counter` TaskLocal): the M46.7 heartbeat reads
/// it, the M60.5 cancel flag rides on it, and it is the side channel that
/// meters a generation which never delivered its terminal `.usage` (#248,
/// #219). The Guide path emits one `.text` at completion, so its loop
/// increments `tokens` directly (M46.8).
public final class HeartbeatCounter: @unchecked Sendable, DecodeProgressCounter {
    public struct Snapshot {
        public let tokens: Int
        public let lastLoggedTokens: Int
        public let lastLoggedAt: TimeInterval
        /// M49.3 — current setup sub-stage (e.g. "compile-dfa",
        /// "build-vocab"). nil ⇒ either not in setup OR setup
        /// stage not annotated by the decode path.
        public let setupStage: String?
    }
    private let lock = NSLock()
    private var tokens = 0
    private var promptTokens = 0
    private var reported = TokenUsage.zero
    private var lastLoggedTokens = 0
    private var lastLoggedAt: TimeInterval = 0
    private var setupStage: String? = nil
    private var cancelled = false

    public init() {}

    public func cancelGeneration() {
        lock.withLock { cancelled = true }
    }

    public var isCancelled: Bool {
        lock.withLock { cancelled }
    }

    public func incrementToken() {
        lock.withLock { tokens += 1 }
    }

    public func recordPromptTokens(_ count: Int) {
        lock.withLock { promptTokens = count }
    }

    /// The terminal `.usage` the generation stream delivered, when it did.
    public func recordReportedUsage(_ usage: TokenUsage) {
        lock.withLock { reported = usage }
    }

    public var reportedUsage: TokenUsage {
        lock.withLock { reported }
    }

    /// Tokens consumed so far: the prefilled prompt plus decoded tokens. A
    /// lower bound: the drain counts `.text` chunks, which can carry several
    /// tokens, and a free tool call's argument tokens arrive as one event.
    public var progressUsage: TokenUsage {
        lock.withLock {
            TokenUsage(promptTokens: promptTokens, completionTokens: tokens)
        }
    }

    public func setSetupStage(_ stage: String?) {
        lock.withLock { setupStage = stage }
    }

    public func snapshot() -> Snapshot {
        lock.withLock {
            Snapshot(
                tokens: tokens,
                lastLoggedTokens: lastLoggedTokens,
                lastLoggedAt: lastLoggedAt,
                setupStage: setupStage)
        }
    }

    public func markLogged(elapsedAt: TimeInterval, tokens: Int) {
        lock.withLock {
            lastLoggedAt = elapsedAt
            lastLoggedTokens = tokens
        }
    }
}
