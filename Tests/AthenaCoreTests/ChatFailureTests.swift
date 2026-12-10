import AthenaCore
import AthenaServerKit
import XCTest

final class ChatFailureTests: XCTestCase {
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

    func testClassifiedErrorPassesThroughItsOwnMessage() {
        let e = AthenaError.moduleLoadFailed(
            .llm, model: "m", reason: "r", cause: nil)
        XCTAssertNotEqual(e.message, e.clientMessage)
        XCTAssertEqual(ChatFailure.envelope(for: e).message, e.message)
    }

    func testFailureAfterDecodeMetersReportedUsage() {
        let u = TokenUsage(promptTokens: 120, completionTokens: 512)
        XCTAssertEqual(ChatFailure.usageToMeter(afterFailure: u), u)
    }

    func testFailureBeforeDecodeMetersNothing() {
        XCTAssertNil(ChatFailure.usageToMeter(afterFailure: .zero))
    }
}
