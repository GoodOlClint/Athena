import AthenaCore
import Foundation
import XCTest

@testable import AthenaEmbedding

/// #235 — the per-input ceiling is min(32_768, the model's position table).
final class EmbeddingInputCeilingTests: XCTestCase {
    func testInputPastPositionTableIs400NamingTheCeiling() throws {
        XCTAssertThrowsError(
            try MLXEmbeddingModule.checkInputLengths(
                [10, 513], maxPositionEmbeddings: 512)
        ) { error in
            guard let e = error as? AthenaError,
                case let .inputTooLong(_, tokens, maxTokens) = e
            else { return XCTFail("expected inputTooLong, got \(error)") }
            XCTAssertEqual(tokens, 513)
            XCTAssertEqual(maxTokens, 512)
            XCTAssertEqual(e.httpStatus, 400)
            XCTAssertTrue(e.message.contains("512"))
        }
    }

    func testInputAtThePositionTableIsAccepted() throws {
        try MLXEmbeddingModule.checkInputLengths(
            [512], maxPositionEmbeddings: 512)
    }

    func testCeilingNeverExceedsTheFlatCap() {
        XCTAssertEqual(
            MLXEmbeddingModule.inputCeiling(maxPositionEmbeddings: 131_072),
            32_768)
        XCTAssertEqual(
            MLXEmbeddingModule.inputCeiling(maxPositionEmbeddings: nil), 32_768)
    }

    /// RoBERTa numbers positions from pad_token_id + 1: 514 entries, pad 1.
    func testPaddingAwarePositionTableReservesItsOffset() throws {
        let reserved = MLXEmbeddingModule.reservedPositions(
            modelType: "roberta", padTokenId: 1)
        XCTAssertEqual(reserved, 2)
        try MLXEmbeddingModule.checkInputLengths(
            [512], maxPositionEmbeddings: 514, reservedPositions: reserved)
        XCTAssertThrowsError(
            try MLXEmbeddingModule.checkInputLengths(
                [513], maxPositionEmbeddings: 514, reservedPositions: reserved))
        XCTAssertEqual(
            MLXEmbeddingModule.reservedPositions(
                modelType: "bert", padTokenId: 0), 0)
    }

    /// #253 — camembert and xlm-roberta-xl share RoBERTa's padding offset.
    /// The pinned substrate cannot load either type yet; the offset applies
    /// once the substrate loads them with padding-aware position ids.
    func testRobertaFamilyVariantsReserveTheSameOffset() throws {
        for type in ["camembert", "xlm-roberta-xl"] {
            let reserved = MLXEmbeddingModule.reservedPositions(
                modelType: type, padTokenId: 1)
            XCTAssertEqual(reserved, 2, type)
            try MLXEmbeddingModule.checkInputLengths(
                [512], maxPositionEmbeddings: 514, reservedPositions: reserved)
            XCTAssertThrowsError(
                try MLXEmbeddingModule.checkInputLengths(
                    [513], maxPositionEmbeddings: 514,
                    reservedPositions: reserved), type
            ) { error in
                XCTAssertEqual((error as? AthenaError)?.httpStatus, 400, type)
            }
        }
    }

    private final class ReadCounter: @unchecked Sendable {
        private let lock = NSLock()
        private var n = 0
        var count: Int { lock.withLock { n } }
        func read(_ url: URL) -> Data? {
            lock.withLock { n += 1 }
            return try? Data(contentsOf: url)
        }
    }

    private func modelDir(_ name: String, type: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("emb-\(UUID().uuidString)/\(name)")
        try FileManager.default.createDirectory(
            at: dir, withIntermediateDirectories: true)
        try Data(
            #"{"model_type":"\#(type)","pad_token_id":1,"max_position_embeddings":514}"#
                .utf8
        ).write(to: dir.appendingPathComponent("config.json"))
        return dir
    }

    /// #253 — the offset is read once when the model loads; the embed path
    /// reads the stored value, so it neither re-reads `config.json` nor loses
    /// the offset when the store entry disappears after the load.
    func testPositionOffsetIsReadOnceAtLoad() async throws {
        let dir = try modelDir("rob", type: "roberta")
        defer {
            try? FileManager.default.removeItem(
                at: dir.deletingLastPathComponent())
        }
        let counter = ReadCounter()
        let m = MLXEmbeddingModule(
            modelStoreRoot: dir.deletingLastPathComponent(),
            readConfig: { counter.read($0) })

        await m.bindResident("rob", from: dir)
        XCTAssertEqual(counter.count, 1)
        try FileManager.default.removeItem(at: dir)
        let first = await m.residentPositionOffset()
        let second = await m.residentPositionOffset()
        XCTAssertEqual(first, 2)
        XCTAssertEqual(second, 2)
        XCTAssertEqual(counter.count, 1, "embeds do not re-read config.json")
    }

    /// #253 — with no model store, a model named by HF id is refused with the
    /// standard load-failure error instead of loading without its offset.
    func testOffStoreLoadIsRefused() async throws {
        let counter = ReadCounter()
        let m = MLXEmbeddingModule(
            modelStoreRoot: nil, readConfig: { counter.read($0) })
        do {
            try await m.load(
                reservation: MemoryReservation(
                    module: .textEmbedding, bytes: 1,
                    model: "FacebookAI/roberta-base"))
            XCTFail("expected the off-store load to be refused")
        } catch let e as AthenaError {
            guard case .moduleLoadFailed(_, let model, let reason, _) = e else {
                return XCTFail("expected moduleLoadFailed, got \(e)")
            }
            XCTAssertEqual(model, "FacebookAI/roberta-base")
            XCTAssertTrue(reason.contains("not in the model store"), reason)
        }
        XCTAssertEqual(counter.count, 0)
    }

    /// #253 — each load replaces the offset: a RoBERTa model then a BERT
    /// model in the same slot reserve 2 then 0 positions.
    func testRebindReplacesThePositionOffset() async throws {
        let rob = try modelDir("rob", type: "roberta")
        let bert = try modelDir("bert", type: "bert")
        defer {
            for d in [rob, bert] {
                try? FileManager.default.removeItem(
                    at: d.deletingLastPathComponent())
            }
        }
        let m = MLXEmbeddingModule()
        await m.bindResident("rob", from: rob)
        let first = await m.residentPositionOffset()
        XCTAssertEqual(first, 2)
        await m.bindResident("bert", from: bert)
        let second = await m.residentPositionOffset()
        XCTAssertEqual(second, 0)
    }
}

extension EmbeddingInputCeilingTests {
    // #217 — inside the gate, an embed for a model the slot does not hold
    // throws the retryable sentinel instead of loading that model there.
    func testEmbedRefusesInGateSwap() async throws {
        let dir = try modelDir("rob", type: "roberta")
        defer {
            try? FileManager.default.removeItem(
                at: dir.deletingLastPathComponent())
        }
        try Data("x".utf8).write(
            to: dir.appendingPathComponent("model.safetensors"))
        let m = MLXEmbeddingModule(modelStoreRoot: dir.deletingLastPathComponent())

        do {
            _ = try await m.embed(["hi"], model: "rob")
            XCTFail("expected residentModelChanged")
        } catch let e as AthenaError {
            XCTAssertEqual(
                e,
                .residentModelChanged(
                    module: .textEmbedding, requested: "rob", resident: nil))
        }
    }
}
