import Foundation
import XCTest

@testable import AthenaCore
@testable import AthenaTranscription

/// #288 — a diarization unload or rebind runs while its caller holds the
/// inference gate, so it must not wait for a diarize task still queued for that
/// gate.
final class DiarizationGatedUnloadTests: XCTestCase {

    private struct SetupTimeout: Error { let step: String }

    private actor Done {
        private(set) var value = false
        func set() { value = true }
    }

    private static func wav(samples: Int) -> Data {
        let sr: UInt32 = 16_000
        let dataBytes = UInt32(samples) * 2
        var d = Data()
        func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
        func u16(_ v: UInt16) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
        d.append(contentsOf: Array("RIFF".utf8))
        u32(36 + dataBytes)
        d.append(contentsOf: Array("WAVE".utf8))
        d.append(contentsOf: Array("fmt ".utf8))
        u32(16)
        u16(1)
        u16(1)
        u32(sr)
        u32(sr * 2)
        u16(2)
        u16(16)
        d.append(contentsOf: Array("data".utf8))
        u32(dataBytes)
        d.append(Data(count: Int(dataBytes)))
        return d
    }

    private static func until(
        _ what: String, _ cond: @Sendable () async -> Bool
    ) async throws {
        let deadline = Date().addingTimeInterval(10)
        while !(await cond()) {
            guard Date() < deadline else { throw SetupTimeout(step: what) }
            try await Task.sleep(nanoseconds: 5_000_000)
        }
    }

    /// Diarize D1 waits for the gate behind a holder; diarize D2 is chained
    /// behind D1; a gated unload queues behind D1. When D1 finishes, the unload
    /// holds the gate while D2 waits for it, and a later acquisition must still
    /// complete.
    func testGatedUnloadDoesNotWaitForAQueuedDiarize() async throws {
        let gate = InferenceGate.shared
        let m = MLXDiarizationModule()
        let audio = Self.wav(samples: 8_000)

        let (release, releaseCont) = AsyncStream<Void>.makeStream()
        let holder = Task {
            try await gate.withExclusiveExecution {
                for await _ in release { break }
            }
        }
        try await Self.until("holder") { await gate.isHeld }

        let d1 = Task { try? await m.diarize(audio: audio, filename: "a.wav") }
        try await Self.until("d1 queued") { await gate.waiterCount == 1 }
        let d2 = Task { try? await m.diarize(audio: audio, filename: "b.wav") }
        try await Self.until("d2 registered") { await m.generateSeq == 2 }
        let unload = Task {
            try await gate.withExclusiveExecution { await m.unload() }
        }
        try await Self.until("unload queued") { await gate.waiterCount == 2 }

        releaseCont.finish()
        try await holder.value

        let done = Done()
        Task {
            try await gate.withExclusiveExecution {}
            await done.set()
        }
        var finished = false
        for _ in 0 ..< 500 where !finished {
            try await Task.sleep(nanoseconds: 10_000_000)
            finished = await done.value
        }
        XCTAssertTrue(finished, "a later gate acquisition never completed")
        guard finished else { return }
        try await unload.value
        _ = await d1.value
        _ = await d2.value
    }
}
