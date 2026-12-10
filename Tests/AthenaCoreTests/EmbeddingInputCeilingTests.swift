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
    /// once it can.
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

    private func robertaModelDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("emb-\(UUID().uuidString)/rob")
        try FileManager.default.createDirectory(
            at: dir, withIntermediateDirectories: true)
        try Data(
            #"{"model_type":"roberta","pad_token_id":1,"max_position_embeddings":514}"#
                .utf8
        ).write(to: dir.appendingPathComponent("config.json"))
        return dir
    }

    /// #253 — the offset is read once when the model loads; the embed path
    /// reads the stored value, so it neither re-reads `config.json` nor loses
    /// the offset when the store entry disappears after the load.
    func testPositionOffsetIsReadOnceAtLoad() async throws {
        let dir = try robertaModelDir()
        defer {
            try? FileManager.default.removeItem(
                at: dir.deletingLastPathComponent())
        }
        let counter = ReadCounter()
        let m = MLXEmbeddingModule(
            modelStoreRoot: dir.deletingLastPathComponent(),
            readConfig: { counter.read($0) })

        let reserved = await m.reservedPositions(inModelAt: dir)
        await m.bindResident("rob", reservedPositions: reserved)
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
            XCTAssertEqual(e.code, "module_load_failed")
            XCTAssertEqual(e.failedModel, "FacebookAI/roberta-base")
        }
        XCTAssertEqual(counter.count, 0)
    }
}
