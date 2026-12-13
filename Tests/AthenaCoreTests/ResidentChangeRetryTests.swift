import Foundation
import XCTest

@testable import AthenaCore
@testable import AthenaLLM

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

    // #287 — a batched row queued for one model whose slot no longer holds it
    // when the batch drives gets the sentinel first, with no tokens.
    func testBatchRowForSwappedOutModelYieldsResidentChangeFirst() async throws {
        let m = MLXLLMModule(
            modelStoreRoot: FileManager.default.temporaryDirectory,
            configuredDefault: "llm-a")
        let (events, cont) = AsyncStream<GenChunk>.makeStream()
        await m.runOneBatch([
            BatchPending(
                uid: 0, model: "llm-a", promptTokens: [1], promptCount: 1,
                maxTokens: 1, sampler: { $0 }, kvBytes: 0, continuation: cont,
                progress: nil)
        ])
        cont.finish()

        var got: [GenChunk] = []
        for await e in events { got.append(e) }

        guard case .error(let e)? = got.first else {
            return XCTFail("expected an error first, got \(Self.describe(got))")
        }
        XCTAssertEqual(
            e, .residentModelChanged(module: .llm, requested: "llm-a", resident: nil))
        XCTAssertEqual(got.count, 1)
    }

    // #287 — the slot was swapped to another model: rows queued for the old
    // one get the sentinel, rows for the resident one drive.
    func testBatchRowsForAnotherResidentModelAreRefused() async {
        func row(_ uid: Int, _ model: String) -> (BatchPending, AsyncStream<GenChunk>) {
            let (events, cont) = AsyncStream<GenChunk>.makeStream()
            return (
                BatchPending(
                    uid: uid, model: model, promptTokens: [1], promptCount: 1,
                    maxTokens: 1, sampler: { $0 }, kvBytes: 0,
                    continuation: cont, progress: nil),
                events
            )
        }
        let (a, aEvents) = row(0, "llm-a")
        let (b, _) = row(1, "llm-b")

        let kept = MLXLLMModule.rowsForResident([a, b], resident: "llm-b")

        XCTAssertEqual(kept.map(\.uid), [1])
        for r in [a, b] { r.continuation.finish() }
        var got: [GenChunk] = []
        for await e in aEvents { got.append(e) }
        guard case .error(let e)? = got.first, got.count == 1 else {
            return XCTFail("expected only the sentinel, got \(Self.describe(got))")
        }
        XCTAssertEqual(
            e,
            .residentModelChanged(module: .llm, requested: "llm-a", resident: "llm-b"))
    }

    // #287 — admission runs after the resident check: a queued row for a
    // swapped-out model gets the sentinel, not memory_budget_exceeded.
    func testQueuedRowForSwappedOutModelIsRefusedBeforeAdmission() async {
        let m = MLXLLMModule(
            modelStoreRoot: FileManager.default.temporaryDirectory,
            configuredDefault: "llm-a")
        BatchScheduler.admissionInputsProvider = { (0, 0) }
        defer { BatchScheduler.admissionInputsProvider = nil }
        let (events, cont) = AsyncStream<GenChunk>.makeStream()
        await m.enqueueForTest(
            BatchPending(
                uid: 0, model: "llm-a", promptTokens: [1], promptCount: 1,
                maxTokens: 1, sampler: { $0 }, kvBytes: 1, continuation: cont,
                progress: nil))

        let admitted = await m.takeBatch()
        cont.finish()

        XCTAssertTrue(admitted.isEmpty)
        var got: [GenChunk] = []
        for await e in events { got.append(e) }
        guard case .error(let e)? = got.first else {
            return XCTFail("expected an error first, got \(Self.describe(got))")
        }
        XCTAssertEqual(
            e, .residentModelChanged(module: .llm, requested: "llm-a", resident: nil))
    }
}

extension MLXLLMModule {
    fileprivate func enqueueForTest(_ p: BatchPending) { batchQueue.append(p) }
}
