import AthenaCore
import AthenaServerKit
import XCTest

final class ChatFailureTests: XCTestCase {
    // #217 — an exhausted resident-change retry on the blocking chat path
    // carries the retry delay the response header needs.
    func testResidentModelChangedCarriesRetryAfter() {
        let f = ChatFailure.envelope(
            for: AthenaError.residentModelChanged(
                module: .llm, requested: "b", resident: "a"))
        XCTAssertEqual(f.status, 503)
        XCTAssertEqual(f.code, "model_contended")
        XCTAssertEqual(f.retryAfterSeconds, 1)
        XCTAssertNil(
            ChatFailure.envelope(
                for: AthenaError.modelNotAvailable(
                    requested: "x", available: [])
            ).retryAfterSeconds)
    }

    func testRejectedToolCallMapsTo502ServerError() {
        let f = ChatFailure.envelope(
            for: AthenaError.rejectedToolCall(
                reason: "incomplete_output", rawTextByteCount: 42))
        XCTAssertEqual(f.status, 502)
        XCTAssertEqual(f.type, "server_error")
        XCTAssertEqual(f.code, "rejected_tool_call")
        XCTAssertNil(f.logDetail)
    }

    func testModelNotAvailableMapsTo400InvalidRequest() {
        let f = ChatFailure.envelope(
            for: AthenaError.modelNotAvailable(
                requested: "nope", available: ["a"]))
        XCTAssertEqual(f.status, 400)
        XCTAssertEqual(f.type, "invalid_request_error")
        XCTAssertEqual(f.code, "model_not_available")
    }

    func testUnclassifiedErrorIsClassifiedForTheLLMModule() {
        struct Boom: Error {}
        let f = ChatFailure.envelope(for: Boom())
        XCTAssertEqual(f.status, 500)
        XCTAssertEqual(f.code, "module_load_failed")
        XCTAssertEqual(f.message, "Module llm failed to load.")
        XCTAssertNotNil(f.logDetail)
    }

    func testUnclassifiedMetalOOMKeepsItsClassifiedStatus() {
        struct MetalAlloc: Error, CustomStringConvertible {
            var description: String { "[metal::malloc] out of memory" }
        }
        let f = ChatFailure.envelope(for: MetalAlloc())
        XCTAssertEqual(f.status, 503)
        XCTAssertEqual(f.code, "metal_oom")
        XCTAssertEqual(f.type, "server_error")
    }

    func testClassifiedErrorPassesThroughItsOwnMessage() {
        let e = AthenaError.moduleLoadFailed(
            .llm, model: "m", reason: "r", cause: nil)
        XCTAssertNotEqual(e.message, e.clientMessage)
        XCTAssertEqual(ChatFailure.envelope(for: e).message, e.message)
    }

    func testFailureAfterDecodeMetersReportedUsage() {
        let u = TokenUsage(promptTokens: 120, completionTokens: 512)
        XCTAssertEqual(
            ChatFailure.usageToMeter(
                reported: u,
                progress: TokenUsage(promptTokens: 120, completionTokens: 7)),
            u)
    }

    func testFailureWithNoUsageOrPrefillMetersNothing() {
        XCTAssertNil(ChatFailure.usageToMeter(reported: .zero, progress: .zero))
    }

    // #248 / #219 item 1: a deadline or disconnect ends the drain before the
    // terminal `.usage`, so only the progress side channel knows the cost.
    func testInterruptedDecodeMetersProgressSoFar() {
        let counter = HeartbeatCounter()
        counter.recordPromptTokens(300)
        for _ in 0 ..< 40 { counter.incrementToken() }
        XCTAssertEqual(
            ChatFailure.usageToMeter(
                reported: counter.reportedUsage,
                progress: counter.progressUsage),
            TokenUsage(promptTokens: 300, completionTokens: 40))
    }

    func testReportedUsageIsRecordedOnTheCounter() {
        let counter = HeartbeatCounter()
        let u = TokenUsage(promptTokens: 9, completionTokens: 3)
        counter.recordReportedUsage(u)
        XCTAssertEqual(counter.reportedUsage, u)
    }

    // #219 item 2: a disconnect (CancellationError from the deadline timer,
    // an InferenceGate waiter, or the drain) is a client-closed outcome.
    func testCancellationMapsToClientClosedWithoutLog() {
        let f = ChatFailure.envelope(for: CancellationError())
        XCTAssertEqual(f.status, 499)
        XCTAssertEqual(f.code, "client_closed_request")
        XCTAssertNil(f.logDetail)
    }

    func testClassifyMapsCancellationToClientClosed() {
        XCTAssertEqual(
            AthenaError.classify(CancellationError(), module: .llm).code,
            "client_closed_request")
    }

    func testCancelledBodyReadIsClientClosedNotInvalidBody() {
        let f = ChatFailure.bodyReadEnvelope(for: CancellationError())
        XCTAssertEqual(f.status, 499)
        XCTAssertEqual(f.code, "client_closed_request")
    }

    func testMalformedBodyIsStillInvalidBody() {
        struct Bad: Error {}
        let f = ChatFailure.bodyReadEnvelope(for: Bad())
        XCTAssertEqual(f.status, 400)
        XCTAssertEqual(f.code, "invalid_body")
        XCTAssertEqual(f.type, "invalid_request_error")
    }

    func testClientClosedIsNotCountedAsAnError() {
        XCTAssertFalse(
            MetricsMiddleware<AppRequestContext>.countsAsError(status: 499))
        XCTAssertTrue(
            MetricsMiddleware<AppRequestContext>.countsAsError(status: 400))
        XCTAssertTrue(
            MetricsMiddleware<AppRequestContext>.countsAsError(status: 500))
        XCTAssertFalse(
            MetricsMiddleware<AppRequestContext>.countsAsError(status: 200))
    }
}
