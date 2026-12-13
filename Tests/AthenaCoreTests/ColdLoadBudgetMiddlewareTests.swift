import AthenaCore
import HTTPTypes
import Hummingbird
import Logging
import NIOCore
import NIOEmbedded
import XCTest

@testable import AthenaServerKit

/// #290 — the handler runs under a fresh per-request `ColdLoadBudget`.
final class ColdLoadBudgetMiddlewareTests: XCTestCase {

    func testHandlerRunsUnderAFreshBudget() async throws {
        let mw = ColdLoadBudgetMiddleware<BasicRequestContext>()
        let context = BasicRequestContext(
            source: ApplicationRequestContextSource(
                channel: EmbeddedChannel(), logger: Logger(label: "test")))
        let request = Request(
            head: HTTPRequest(
                method: .get, scheme: "http", authority: "localhost",
                path: "/v1/embeddings"),
            body: RequestBody(buffer: ByteBuffer()))

        var seen: [ColdLoadBudget] = []
        for _ in 0 ..< 2 {
            _ = try await mw.handle(request, context: context) { _, _ in
                let budget = try XCTUnwrap(ColdLoadBudget.current)
                seen.append(budget)
                return Response(status: .ok)
            }
        }

        XCTAssertNil(ColdLoadBudget.current)
        XCTAssertEqual(seen.count, 2)
        XCTAssertFalse(seen[0] === seen[1])
    }
}
