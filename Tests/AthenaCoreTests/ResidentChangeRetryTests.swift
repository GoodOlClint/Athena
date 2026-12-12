import AthenaLLM
import Foundation
import XCTest

@testable import AthenaCore

/// #217 — inside the inference gate a module refuses to swap models (the swap
/// would skip admission) and throws `residentModelChanged`; the server re-runs
/// the governed bind and retries, at most twice.
final class ResidentChangeRetryTests: XCTestCase {

    private actor Fixed: ModelSelectable {
        nonisolated var moduleID: ModuleID { .textEmbedding }
        private let models: [String]
        private let resident: String?
        init(models: [String], resident: String?) {
            self.models = models
            self.resident = resident
        }
        func allowedModelIds() -> [String] { models }
        func defaultModelId() -> String { models.first ?? "" }
        func residentModelId() -> String? { resident }
        func rebind(to id: String?) async throws {}
        func admissionEstimate(forModel id: String?) throws
            -> (model: String, bytes: Int)
        { (id ?? "", 0) }
    }

    private final class Count: @unchecked Sendable {
        private let lock = NSLock()
        private var n = 0
        func bump() -> Int {
            lock.lock()
            defer { lock.unlock() }
            n += 1
            return n
        }
        var value: Int {
            lock.lock()
            defer { lock.unlock() }
            return n
        }
    }

    private static let changed = AthenaError.residentModelChanged(
        module: .llm, requested: "b", resident: "a")

    private static func stream(_ events: [GenChunk]) -> AsyncStream<GenChunk> {
        AsyncStream { c in
            for e in events { c.yield(e) }
            c.finish()
        }
    }

    private static func describe(_ events: [GenChunk]) -> [String] {
        events.map {
            switch $0 {
            case .text(let t): return "text:\(t)"
            case .error(let e): return "error:\(e.code)"
            case .finish: return "finish"
            default: return "other"
            }
        }
    }

    func testRequireResidentThrowsWhenAnotherModelIsResident() async {
        let slot = Fixed(models: ["a", "b"], resident: "a")
        do {
            try await slot.requireResident("b")
            XCTFail("expected residentModelChanged")
        } catch let e as AthenaError {
            XCTAssertEqual(
                e,
                .residentModelChanged(
                    module: .textEmbedding, requested: "b", resident: "a"))
        } catch { XCTFail("\(error)") }
    }

    func testRequireResidentThrowsOnEmptySlot() async {
        let slot = Fixed(models: ["a"], resident: nil)
        do {
            try await slot.requireResident("a")
            XCTFail("expected residentModelChanged")
        } catch let e as AthenaError {
            XCTAssertEqual(
                e,
                .residentModelChanged(
                    module: .textEmbedding, requested: "a", resident: nil))
        } catch { XCTFail("\(error)") }
    }

    func testRequireResidentAcceptsStoreAliasOfResident() async throws {
        let slot = Fixed(models: ["org/model-a"], resident: "org/model-a")
        try await slot.requireResident("model-a")
    }

    func testResidentModelChangedIsRetryable503() {
        let e = Self.changed
        XCTAssertEqual(e.httpStatus, 503)
        XCTAssertEqual(e.code, "model_contended")
        XCTAssertEqual(e.type, "server_error")
        XCTAssertEqual(e.retryAfterSeconds, 1)
        XCTAssertNil(
            AthenaError.memoryBudgetExceeded(
                requested: 1, available: 0, module: .llm
            ).retryAfterSeconds)
    }

    func testModuleLoadingIs503WithFiveSecondRetry() {
        let e = AthenaError.moduleLoading(.llm)
        XCTAssertEqual(e.httpStatus, 503)
        XCTAssertEqual(e.code, "module_loading")
        XCTAssertEqual(e.retryAfterSeconds, 5)
    }

    // A retry whose governed bind is still loading ends there: no further
    // attempt runs.
    func testRetryStopsWhenRebindReportsLoading() async {
        let attempts = Count()
        do {
            _ = try await MemoryGovernor.retryingResidentChange(
                rebind: { throw AthenaError.moduleLoading(.llm) }
            ) { () async throws -> Int in
                _ = attempts.bump()
                throw Self.changed
            }
            XCTFail("expected moduleLoading")
        } catch let e as AthenaError {
            XCTAssertEqual(e, .moduleLoading(.llm))
        } catch { XCTFail("\(error)") }
        XCTAssertEqual(attempts.value, 1)
    }

    func testRetryRebindsThenSucceeds() async throws {
        let attempts = Count()
        let rebinds = Count()

        let v = try await MemoryGovernor.retryingResidentChange(
            rebind: { _ = rebinds.bump() }
        ) { () async throws -> Int in
            if attempts.bump() == 1 { throw Self.changed }
            return 7
        }

        XCTAssertEqual(v, 7)
        XCTAssertEqual(attempts.value, 2)
        XCTAssertEqual(rebinds.value, 1)
    }

    func testRetryGivesUpAfterTwoRetries() async {
        let attempts = Count()
        let rebinds = Count()
        do {
            _ = try await MemoryGovernor.retryingResidentChange(
                rebind: { _ = rebinds.bump() }
            ) { () async throws -> Int in
                _ = attempts.bump()
                throw Self.changed
            }
            XCTFail("expected residentModelChanged")
        } catch let e as AthenaError {
            XCTAssertEqual(e, Self.changed)
        } catch { XCTFail("\(error)") }
        XCTAssertEqual(attempts.value, 3)
        XCTAssertEqual(rebinds.value, 2)
    }

    func testRetryLeavesOtherErrorsAlone() async {
        let rebinds = Count()
        let other = AthenaError.memoryBudgetExceeded(
            requested: 1, available: 0, module: .llm)
        do {
            _ = try await MemoryGovernor.retryingResidentChange(
                rebind: { _ = rebinds.bump() }
            ) { () async throws -> Int in throw other }
            XCTFail("expected the error")
        } catch let e as AthenaError {
            XCTAssertEqual(e, other)
        } catch { XCTFail("\(error)") }
        XCTAssertEqual(rebinds.value, 0)
    }

    func testStreamRestartsWhenFirstEventIsResidentChange() async {
        let starts = Count()
        let rebinds = Count()

        let out = GenChunk.retryingResidentChange(
            rebind: { _ = rebinds.bump() }
        ) {
            starts.bump() == 1
                ? Self.stream([.error(Self.changed)])
                : Self.stream([.text("hi"), .finish(.stop)])
        }
        var events: [GenChunk] = []
        for await e in out { events.append(e) }

        XCTAssertEqual(Self.describe(events), ["text:hi", "finish"])
        XCTAssertEqual(starts.value, 2)
        XCTAssertEqual(rebinds.value, 1)
    }

    func testStreamYieldsSentinelAfterRetriesRunOut() async {
        let starts = Count()
        let out = GenChunk.retryingResidentChange(rebind: {}) {
            _ = starts.bump()
            return Self.stream([.error(Self.changed)])
        }
        var events: [GenChunk] = []
        for await e in out { events.append(e) }

        XCTAssertEqual(Self.describe(events), ["error:model_contended"])
        XCTAssertEqual(starts.value, 3)
    }

    func testStreamCommitsOnceAnotherEventComesFirst() async {
        let starts = Count()
        let rebinds = Count()
        let out = GenChunk.retryingResidentChange(
            rebind: { _ = rebinds.bump() }
        ) {
            _ = starts.bump()
            return Self.stream([.text("x"), .error(Self.changed)])
        }
        var events: [GenChunk] = []
        for await e in out { events.append(e) }

        XCTAssertEqual(
            Self.describe(events), ["text:x", "error:model_contended"])
        XCTAssertEqual(starts.value, 1)
        XCTAssertEqual(rebinds.value, 0)
    }

    func testStreamPassesOtherFirstErrorsThrough() async {
        let starts = Count()
        let out = GenChunk.retryingResidentChange(rebind: {}) {
            _ = starts.bump()
            return Self.stream([
                .error(.modelNotAvailable(requested: "x", available: []))
            ])
        }
        var events: [GenChunk] = []
        for await e in out { events.append(e) }

        XCTAssertEqual(Self.describe(events), ["error:model_not_available"])
        XCTAssertEqual(starts.value, 1)
    }

    func testStreamSurfacesAFailedRebind() async {
        let out = GenChunk.retryingResidentChange(
            rebind: {
                throw AthenaError.memoryBudgetExceeded(
                    requested: 1, available: 0, module: .llm)
            }
        ) { Self.stream([.error(Self.changed)]) }
        var events: [GenChunk] = []
        for await e in out { events.append(e) }

        XCTAssertEqual(Self.describe(events), ["error:memory_budget_exceeded"])
    }

    // The LLM decode checks the slot inside the gate and yields the sentinel as
    // its first event instead of loading the model there.
    func testMLXLLMDecodeOnWrongSlotYieldsResidentChangeFirst() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("athena-217r3-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let dir = root.appendingPathComponent("llm-a", isDirectory: true)
        try FileManager.default.createDirectory(
            at: dir, withIntermediateDirectories: true)
        try Data(#"{"model_type":"llama"}"#.utf8).write(
            to: dir.appendingPathComponent("config.json"))
        try Data("x".utf8).write(
            to: dir.appendingPathComponent("model.safetensors"))
        let m = MLXLLMModule(modelStoreRoot: root, configuredDefault: "llm-a")

        var first: GenChunk?
        for await e in m.generateMetered(
            NativeChatRequest(
                model: "llm-a",
                messages: [ChatTurn(role: "user", content: "hi")]))
        {
            first = e
            break
        }

        guard case .error(let e)? = first else {
            return XCTFail("expected an error first, got \(String(describing: first))")
        }
        XCTAssertEqual(
            e, .residentModelChanged(module: .llm, requested: "llm-a", resident: nil))
    }
}
