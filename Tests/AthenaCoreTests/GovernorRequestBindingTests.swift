import AthenaLLM
import Foundation
import XCTest

@testable import AthenaCore

/// #217, #263, #231, #270 — every model change on the request path is admitted
/// by the governor, and the rebind settles its accounting on what is resident.
final class GovernorRequestBindingTests: XCTestCase {

    private actor Gate {
        private var fired = false
        private var waiters: [CheckedContinuation<Void, Never>] = []
        func fire() {
            fired = true
            for w in waiters { w.resume() }
            waiters.removeAll()
        }
        func wait() async {
            if fired { return }
            await withCheckedContinuation { waiters.append($0) }
        }
    }

    /// One model-selectable slot. `estimates` drive admission; `actual` is the
    /// module's post-load self-report (defaults to the estimate). The first
    /// load parks on `entered`/`release` when given. A model in `failOnce`
    /// fails its first load; `failRebindAfterSwap` makes a rebind bind the
    /// target and then throw.
    private actor Slot: InferenceModule, ModelSelectable {
        nonisolated let id: ModuleID = .textEmbedding
        nonisolated var moduleID: ModuleID { .textEmbedding }
        private let models: [String]
        private let estimates: [String: Int]
        private let actual: [String: Int]
        private var failOnce: Set<String>
        private let park: (entered: Gate, release: Gate)?
        private let loadDelayNs: UInt64
        var failRebindAfterSwap = false
        private var staged: String?
        private var resident: String?
        private(set) var loads = 0
        private(set) var estimateCalls = 0

        init(
            models: [String], estimates: [String: Int],
            actual: [String: Int] = [:], failOnce: Set<String> = [],
            park: (entered: Gate, release: Gate)? = nil,
            loadDelayNs: UInt64 = 0
        ) {
            self.models = models
            self.estimates = estimates
            self.actual = actual
            self.failOnce = failOnce
            self.park = park
            self.loadDelayNs = loadDelayNs
        }
        func setFailRebindAfterSwap() { failRebindAfterSwap = true }
        var residentBytes: Int {
            resident.map { actual[$0] ?? estimates[$0] ?? 0 } ?? 0
        }
        func memoryEstimate() -> Int { estimates[models[0]] ?? 0 }
        func allowedModelIds() -> [String] { models }
        func defaultModelId() -> String { models[0] }
        func residentModelId() -> String? { resident }
        func selectColdLoadModel(_ id: String?) async throws -> String? {
            let name = id ?? models[0]
            staged = name
            return name
        }
        func admissionEstimate(forModel id: String?) throws
            -> (model: String, bytes: Int)
        {
            estimateCalls += 1
            let name = id ?? staged ?? resident ?? models[0]
            return (name, estimates[name] ?? 0)
        }
        func rebind(to id: String?) async throws {
            resident = id ?? models[0]
            if failRebindAfterSwap {
                throw AthenaError.moduleLoadFailed(
                    .textEmbedding, reason: "post-swap failure")
            }
        }
        func load(reservation: MemoryReservation) async throws {
            loads += 1
            if loads == 1, let park {
                await park.entered.fire()
                await park.release.wait()
            }
            if loadDelayNs > 0 { try? await Task.sleep(nanoseconds: loadDelayNs) }
            let name = reservation.model ?? staged ?? models[0]
            if failOnce.remove(name) != nil {
                throw AthenaError.moduleLoadFailed(
                    .textEmbedding, model: name, reason: "cannot load \(name)")
            }
            resident = name
        }
        func unload() async { resident = nil }
    }

    private func slot(_ s: GovernorSnapshot, _ id: ModuleID) -> ModuleSnapshot? {
        s.modules.first { $0.id == id }
    }

    private func llmHoldingBig() async throws -> (MemoryGovernor, StubLLMModule) {
        let gov = MemoryGovernor(totalBudgetBytes: 1_000)
        let l = StubLLMModule(
            reserveBytes: 1, modelIds: ["big", "small"],
            configuredDefault: "small", modelBytes: ["small": 100, "big": 600])
        await gov.register(l, evictable: false)
        try await gov.ensureLoaded(.llm)
        try await gov.gatedRebind(.llm, l, to: "big")
        return (gov, l)
    }

    // #217 — a slot holding model X; for a module that serves its default for
    // an omitted model (the embedder), a request with no `model` resolves to
    // the default Y, which is swapped in through the governor.
    func testOmittedModelSwapsToDefaultThroughAdmission() async throws {
        let (gov, l) = try await llmHoldingBig()
        let before = await gov.snapshot()
        XCTAssertEqual(slot(before, .llm)?.residentBytes, 600)

        let status = try await gov.bindForRequest(
            .llm, l, requested: nil, omittedIsDefault: true, within: 0)

        XCTAssertEqual(status, .loaded)
        let resident = await l.residentModelId()
        XCTAssertEqual(resident, "small")
        let after = await gov.snapshot()
        XCTAssertEqual(slot(after, .llm)?.residentBytes, 100)
        XCTAssertEqual(after.residentBytes, 100)
    }

    // A module that serves the resident model for an omitted model is not
    // swapped by a request with no `model`.
    func testOmittedModelKeepsResidentWhenModuleServesResident() async throws {
        let (gov, l) = try await llmHoldingBig()

        let status = try await gov.bindForRequest(
            .llm, l, requested: nil, omittedIsDefault: false, within: 0)

        XCTAssertEqual(status, .loaded)
        let resident = await l.residentModelId()
        XCTAssertEqual(resident, "big")
    }

    // #263 — a request for B that joins the in-flight cold load of A is
    // refused by admission before it is served, when B cannot fit.
    func testRequestJoiningAnotherModelsLoadIsRefusedWhenOverBudget()
        async throws
    {
        let entered = Gate()
        let release = Gate()
        let m = Slot(
            models: ["a", "b"], estimates: ["a": 100, "b": 5_000],
            park: (entered, release))
        let gov = MemoryGovernor(totalBudgetBytes: 1_000)
        await gov.register(m, evictable: true)

        let first = try await gov.awaitLoad(
            .textEmbedding, model: "a", within: 0)
        XCTAssertEqual(first, .loading)
        await entered.wait()
        let joined = Task {
            try await gov.bindForRequest(
                .textEmbedding, m, requested: "b", omittedIsDefault: false,
                within: 10)
        }
        await release.fire()

        do {
            let status = try await joined.value
            XCTFail("B must be refused, got \(status)")
        } catch let e as AthenaError {
            XCTAssertEqual(e.code, "model_exceeds_memory_budget")
        }
        let resident = await m.residentModelId()
        XCTAssertEqual(resident, "a")
        let loads = await m.loads
        XCTAssertEqual(loads, 1, "B joined A's load instead of starting its own")
    }

    // #231 item 2 — a rebind to the model already resident skips the estimate.
    func testNoOpRebindSkipsAdmissionEstimate() async throws {
        let m = Slot(models: ["a", "b"], estimates: ["a": 100, "b": 200])
        let gov = MemoryGovernor(totalBudgetBytes: 1_000)
        await gov.register(m, evictable: true)
        try await gov.ensureLoaded(.textEmbedding, model: "a")
        let before = await m.estimateCalls

        try await gov.gatedRebind(.textEmbedding, m, to: "a")

        let after = await m.estimateCalls
        XCTAssertEqual(after, before)
    }

    // A rebind to the resident model runs no swap, so it never takes the
    // inference gate and cannot reload weights the governor no longer holds.
    func testNoOpRebindDoesNotRunPerform() async throws {
        let m = Slot(models: ["a", "b"], estimates: ["a": 100, "b": 200])
        let gov = MemoryGovernor(totalBudgetBytes: 1_000)
        await gov.register(m, evictable: true)
        try await gov.ensureLoaded(.textEmbedding, model: "a")
        let ran = Flag()

        try await gov.rebind(.textEmbedding, to: "a") { await ran.set() }

        let didRun = await ran.value
        XCTAssertFalse(didRun)
    }

    private actor Flag {
        private(set) var value = false
        func set() { value = true }
    }

    // #231 item 3 — a rebind that throws with the NEW model resident settles
    // the reservation on the new model's self-report, not `max(old, new)`.
    func testFailedRebindWithNewModelResidentIsReconciled() async throws {
        let m = Slot(
            models: ["a", "b"], estimates: ["a": 100, "b": 300],
            actual: ["b": 250])
        let gov = MemoryGovernor(totalBudgetBytes: 1_000)
        await gov.register(m, evictable: true)
        try await gov.ensureLoaded(.textEmbedding, model: "a")
        await m.setFailRebindAfterSwap()

        do {
            try await gov.gatedRebind(.textEmbedding, m, to: "b")
            XCTFail("the rebind throws")
        } catch {}

        let s = await gov.snapshot()
        XCTAssertEqual(slot(s, .textEmbedding)?.residentBytes, 250)
        XCTAssertEqual(slot(s, .textEmbedding)?.measured, true)
        XCTAssertEqual(s.residentBytes, 250)
    }

    // #231 item 4 — a load naming a model binds it on the cold load, so a
    // default that cannot fit is never loaded first.
    func testEnsureLoadedBindsNamedModel() async throws {
        let m = Slot(models: ["big", "small"], estimates: ["big": 5_000, "small": 100])
        let gov = MemoryGovernor(totalBudgetBytes: 1_000)
        await gov.register(m, evictable: true)

        try await gov.ensureLoaded(.textEmbedding, model: "small")

        let resident = await m.residentModelId()
        XCTAssertEqual(resident, "small")
    }

    // A non-blocking cold load binds the model the caller names even when
    // nothing staged it on the module.
    func testAwaitLoadBindsNamedModelWithoutStaging() async throws {
        let m = Slot(models: ["a", "b"], estimates: ["a": 100, "b": 100])
        let gov = MemoryGovernor(totalBudgetBytes: 1_000)
        await gov.register(m, evictable: true)

        let status = try await gov.awaitLoad(
            .textEmbedding, model: "b", within: 10)

        XCTAssertEqual(status, .loaded)
        let resident = await m.residentModelId()
        XCTAssertEqual(resident, "b")
    }

    // #231 item 6 — a finished rebind leaves no queued turn behind.
    func testRebindTailIsClearedAfterRebind() async throws {
        let m = Slot(models: ["a", "b"], estimates: ["a": 100, "b": 200])
        let gov = MemoryGovernor(totalBudgetBytes: 1_000)
        await gov.register(m, evictable: true)
        try await gov.ensureLoaded(.textEmbedding, model: "a")

        try await gov.gatedRebind(.textEmbedding, m, to: "b")

        let pending = await gov.rebindsPending
        XCTAssertEqual(pending, 0)
    }

    // #231 item 1 — an LLM with no readable weights is admitted on a non-zero
    // floor, not 0.
    func testMLXLLMEstimateHasFloorWithoutWeights() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("athena-231-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let dir = root.appendingPathComponent("pruned-llm", isDirectory: true)
        try FileManager.default.createDirectory(
            at: dir, withIntermediateDirectories: true)
        try Data(#"{"model_type":"llama"}"#.utf8).write(
            to: dir.appendingPathComponent("config.json"))
        try FileManager.default.createSymbolicLink(
            at: dir.appendingPathComponent("model.safetensors"),
            withDestinationURL: root.appendingPathComponent("gone"))
        let m = MLXLLMModule(modelStoreRoot: root, configuredDefault: "pruned-llm")

        let estimate = try await m.admissionEstimate(forModel: "pruned-llm")

        XCTAssertEqual(estimate.bytes, MLXLLMModule.fallbackEstimateBytes)
        XCTAssertGreaterThan(estimate.bytes, 0)
    }

    // #270 — a failure no waiter consumed is not surfaced after the slot has
    // since loaded successfully: a later request for the model loads it fresh.
    func testStaleLoadFailureIsDroppedAfterLaterSuccess() async throws {
        let m = Slot(
            models: ["a", "b"], estimates: ["a": 100, "b": 100],
            failOnce: ["a"])
        let gov = MemoryGovernor(totalBudgetBytes: 1_000)
        await gov.register(m, evictable: true)

        do {
            try await gov.ensureLoaded(.textEmbedding, model: "a")
            XCTFail("a's first load fails")
        } catch {}
        try await gov.ensureLoaded(.textEmbedding, model: "b")
        await gov.unload(.textEmbedding)
        await waitUntil("the slot unloads") {
            await gov.peekLoad(.textEmbedding) != .loaded
        }

        let status = try await gov.awaitLoad(
            .textEmbedding, model: "a", within: 10)

        XCTAssertEqual(status, .loaded)
        let resident = await m.residentModelId()
        XCTAssertEqual(resident, "a")
    }

    // #290 — a request whose every attempt finds the slot cold waits, across
    // its first bind and both #217 retries, at most one cold-load budget.
    func testColdBindsAcrossRetriesShareOneWaitBudget() async throws {
        let gov = MemoryGovernor(totalBudgetBytes: 1_000)
        let s = Slot(
            models: ["a"], estimates: ["a": 100], loadDelayNs: 500_000_000)
        await gov.register(s, evictable: true)
        let budget = 0.6
        let bind: @Sendable () async throws -> Void = {
            switch try await gov.bindForRequest(
                .textEmbedding, s, requested: "a", omittedIsDefault: true,
                within: budget)
            {
            case .loaded: return
            case .loading: throw AthenaError.moduleLoading(.textEmbedding)
            }
        }

        let t0 = Date()
        let outcome: Error? = await ColdLoadBudget.$current.withValue(
            ColdLoadBudget()
        ) {
            do {
                try await bind()
                _ = try await MemoryGovernor.retryingResidentChange(
                    rebind: bind
                ) { () async throws -> Int in
                    await gov.unload(.textEmbedding)
                    throw AthenaError.residentModelChanged(
                        module: .textEmbedding, requested: "a", resident: nil)
                }
                return nil
            } catch { return error }
        }
        let elapsed = Date().timeIntervalSince(t0)

        XCTAssertEqual(
            outcome as? AthenaError, .moduleLoading(.textEmbedding))
        XCTAssertLessThan(elapsed, budget + 0.4)
    }
}
