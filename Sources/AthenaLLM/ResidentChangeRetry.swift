import AthenaCore
import Foundation

extension GenChunk {
    /// ADR 029 (#217) — the stream form of
    /// `MemoryGovernor.retryingResidentChange`. A decode that finds another
    /// model resident yields `.error(residentModelChanged)` as its first
    /// event, before any token, so the stream is replaced by a fresh one after
    /// `rebind`. Any other first event commits to that stream.
    public static func retryingResidentChange(
        retries: Int = MemoryGovernor.residentChangeRetries,
        rebind: @escaping @Sendable () async throws -> Void,
        _ start: @escaping @Sendable () -> AsyncStream<GenChunk>
    ) -> AsyncStream<GenChunk> {
        AsyncStream { continuation in
            let task = Task {
                var left = retries
                while true {
                    var events = start().makeAsyncIterator()
                    let first = await events.next()
                    if case .error(.residentModelChanged)? = first, left > 0 {
                        left -= 1
                        do {
                            try await rebind()
                            if Task.isCancelled { break }
                            continue
                        } catch {
                            continuation.yield(
                                .error(AthenaError.classify(error, module: .llm)))
                            break
                        }
                    }
                    if let first { continuation.yield(first) }
                    while let event = await events.next() {
                        continuation.yield(event)
                    }
                    break
                }
                continuation.finish()
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}
