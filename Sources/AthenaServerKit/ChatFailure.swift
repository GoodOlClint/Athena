import AthenaCore

/// Error classification for the blocking `/v1/chat/completions` path, and
/// the failure-metering decision of the shared blocking collect (used by
/// `/v1/messages` too). MLX-free so tests can pin it (ADR 008).
public enum ChatFailure {
    /// HTTP status and `{"error":{"message","type","code"}}` fields for one
    /// failed chat request.
    public struct Envelope: Equatable, Sendable {
        public let status: Int
        public let message: String
        public let type: String
        public let code: String
        /// Server-log-only detail; nil when the error arrived already
        /// classified (its message is client-safe and nothing else is logged).
        public let logDetail: String?
    }

    public static func envelope(for error: any Error) -> Envelope {
        if let e = error as? AthenaError {
            return Envelope(
                status: e.httpStatus, message: e.message, type: e.type,
                code: e.code, logDetail: nil)
        }
        let e = AthenaError.classify(error, module: .llm)
        return Envelope(
            status: e.httpStatus, message: e.clientMessage, type: e.type,
            code: e.code, logDetail: e.serverDetail ?? e.message)
    }

    /// Usage to charge when a generation ends in a module `.error` chunk:
    /// whatever the stream reported before the error, or nil (charge
    /// nothing) when the failure came before any usage was known.
    public static func usageToMeter(afterFailure reported: TokenUsage) -> TokenUsage? {
        reported == .zero ? nil : reported
    }
}
