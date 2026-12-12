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
        /// Seconds for a `Retry-After` header, when the client should retry.
        public var retryAfterSeconds: Int? = nil
    }

    public static func envelope(for error: any Error) -> Envelope {
        let e = AthenaError.classify(error, module: .llm)
        if error is AthenaError || error is CancellationError {
            return Envelope(
                status: e.httpStatus, message: e.message, type: e.type,
                code: e.code, logDetail: nil,
                retryAfterSeconds: e.retryAfterSeconds)
        }
        return Envelope(
            status: e.httpStatus, message: e.clientMessage, type: e.type,
            code: e.code, logDetail: e.serverDetail ?? e.message,
            retryAfterSeconds: e.retryAfterSeconds)
    }

    /// Envelope for a failure reading or decoding the request body. A
    /// cancelled read means the client disconnected mid-upload.
    public static func bodyReadEnvelope(for error: any Error) -> Envelope {
        if error is CancellationError { return envelope(for: error) }
        return Envelope(
            status: 400, message: "Invalid request body: \(error)",
            type: "invalid_request_error", code: "invalid_body", logDetail: nil)
    }

    /// Usage to charge for a generation that did not complete (a module
    /// `.error` chunk, the request deadline, or a client disconnect): the
    /// usage the stream reported if it got that far, else the tokens the
    /// decode had consumed so far, else nothing.
    public static func usageToMeter(
        reported: TokenUsage, progress: TokenUsage
    ) -> TokenUsage? {
        let u = reported != .zero ? reported : progress
        return u == .zero ? nil : u
    }
}
