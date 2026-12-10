import AthenaTranscription
import Foundation
import XCTest

@testable import AthenaCore

/// Brief item 4a — Metal/MLX OOM is classified to a governed 503,
/// never a bare 500 / process abort. Pure, CI-safe.
final class AthenaErrorTests: XCTestCase {

    private struct Fake: Error, CustomStringConvertible {
        let description: String
    }

    func testDetectsMetalOOMVocabulary() {
        for m in [
            "MLX error: [METAL] out of memory",
            "failed to allocate 4096 MB",
            "Insufficient Memory for MTLBuffer",
            "newBufferWithLength returned nil",
            "cannot allocate region / vm_allocate",
            // The canonical MLX device-allocator failure string — the one a
            // too-large prefill actually throws. Must be flagged so it routes
            // to a 503, not a 500 / process abort.
            "[metal::malloc] Attempting to allocate 119185342464 bytes which "
                + "is greater than the maximum allowed buffer size of "
                + "86571089920 bytes.",
        ] {
            XCTAssertTrue(
                AthenaError.isMetalOOM(Fake(description: m)),
                "should flag: \(m)")
        }
    }

    /// ADR 030 Part 2 (WP2) — the message-string needle check the global error
    /// handler uses (it gets a raw C string, not a Swift `Error`) must agree with
    /// `isMetalOOM` so the handler's degrade decision can't drift from the 503
    /// classification.
    func testMetalOOMMessageMatchesErrorPredicateWP2() {
        let cap =
            "[metal::malloc] Attempting to allocate 111 GB which is greater "
            + "than the maximum allowed buffer size of 80 GB"
        XCTAssertTrue(AthenaError.isMetalOOMMessage(cap))
        XCTAssertTrue(AthenaError.isMetalOOM(Fake(description: cap)))
        XCTAssertFalse(
            AthenaError.isMetalOOMMessage("tokenizer file not found"))
    }

    /// Regression: the canonical `[metal::malloc] … maximum allowed buffer
    /// size` fault must classify to a governed 503, not a bare 500.
    func testClassifyRoutesMetalMallocCapTo503() {
        let err = AthenaError.classify(
            Fake(
                description:
                    "[metal::malloc] Attempting to allocate 1 bytes which is "
                    + "greater than the maximum allowed buffer size of 0 bytes."),
            module: .llm)
        guard case .metalOutOfMemory = err else {
            return XCTFail("expected metalOutOfMemory, got \(err)")
        }
        XCTAssertEqual(err.httpStatus, 503)
    }

    func testIgnoresNonOOMAndAlreadyClassified() {
        XCTAssertFalse(
            AthenaError.isMetalOOM(
                Fake(description: "tokenizer file not found")))
        // An existing AthenaError must not be re-flagged as OOM.
        XCTAssertFalse(
            AthenaError.isMetalOOM(
                AthenaError.moduleNotRegistered(.llm)))
    }

    func testClassifyRoutesOOMTo503AndPassesThrough() {
        let oom = AthenaError.classify(
            Fake(description: "[metal] out of memory"),
            module: .transcription)
        guard case let .metalOutOfMemory(mod, _) = oom else {
            return XCTFail("expected .metalOutOfMemory, got \(oom)")
        }
        XCTAssertEqual(mod, .transcription)
        XCTAssertEqual(oom.httpStatus, 503)
        XCTAssertEqual(oom.code, "metal_oom")

        // Non-OOM substrate failure ⇒ 500 moduleLoadFailed.
        let generic = AthenaError.classify(
            Fake(description: "config.json missing"), module: .llm)
        XCTAssertEqual(generic.httpStatus, 500)
        XCTAssertEqual(generic.code, "module_load_failed")

        // Existing AthenaError passes through untouched.
        let passthrough = AthenaError.classify(
            AthenaError.memoryBudgetExceeded(
                requested: 1, available: 0, module: .llm),
            module: .textEmbedding)
        XCTAssertEqual(passthrough.code, "memory_budget_exceeded")
    }

    func testPromptCacheCapExceededIs503() {
        let e = AthenaError.promptCacheCapExceeded(
            requestedBytes: 9, capBytes: 4)
        XCTAssertEqual(e.httpStatus, 503)
        XCTAssertEqual(e.code, "prompt_cache_cap_exceeded")
        XCTAssertTrue(e.message.contains("9"))
        XCTAssertTrue(e.message.contains("4"))
    }

    // M65.3 — the two input-cap / fail-closed error classes are 400s
    // with stable codes and informative messages.
    func testInputTooLongIs400() {
        let e = AthenaError.inputTooLong(
            module: .textEmbedding, tokens: 99_000, maxTokens: 32_768)
        XCTAssertEqual(e.httpStatus, 400)
        XCTAssertEqual(e.code, "input_too_long")
        XCTAssertTrue(e.message.contains("99000"))
        XCTAssertTrue(e.message.contains("32768"))
    }

    func testStructuredOutputUnavailableIs400() {
        let e = AthenaError.structuredOutputUnavailable(
            detail: "vocab unresolved")
        XCTAssertEqual(e.httpStatus, 400)
        XCTAssertEqual(e.code, "structured_output_unavailable")
        XCTAssertTrue(e.message.contains("vocab unresolved"))
    }

    // NE7 — substrate detail (paths/repo ids/state) must stay OUT of the
    // client-facing `message` and live only in `serverDetail` (server log).
    func testSubstrateDetailNotInClientMessage() {
        let secret = "/Users/op/.athena/models/secret-repo/config.json"
        let load = AthenaError.moduleLoadFailed(.llm, reason: secret)
        XCTAssertFalse(
            load.message.contains(secret),
            "moduleLoadFailed must not leak the substrate reason")
        XCTAssertEqual(load.serverDetail, secret)

        let oom = AthenaError.metalOutOfMemory(
            module: .textEmbedding, detail: secret)
        XCTAssertFalse(
            oom.message.contains(secret),
            "metalOutOfMemory must not leak the detail")
        XCTAssertEqual(oom.serverDetail, secret)

        // Cases that are already client-safe expose no serverDetail.
        XCTAssertNil(AthenaError.requestTimedOut(seconds: 5).serverDetail)
    }

    // Issue #4 — a model that loaded but has no chat template
    // (`TokenizerError.missingChatTemplate`, escaping only on the VLM path)
    // is a 400 client error, NOT a 500 moduleLoadFailed.
    func testDetectsMissingChatTemplateVocabulary() {
        for m in [
            "missingChatTemplate",
            "MLXLMCommon.TokenizerError.missingChatTemplate",
            "This tokenizer does not have a chat template.",
        ] {
            XCTAssertTrue(
                AthenaError.isMissingChatTemplate(Fake(description: m)),
                "should flag: \(m)")
        }
        // Not confused with unrelated failures / already-classified errors.
        XCTAssertFalse(
            AthenaError.isMissingChatTemplate(
                Fake(description: "config.json missing")))
        XCTAssertFalse(
            AthenaError.isMissingChatTemplate(
                AthenaError.moduleNotRegistered(.llm)))
    }

    func testClassifyRoutesMissingChatTemplateTo400() {
        let secret = "/Users/op/.athena/models/gemma-4-base/tokenizer.json"
        let e = AthenaError.classify(
            Fake(description: "missingChatTemplate \(secret)"), module: .llm)
        guard case let .noChatTemplate(mod, _) = e else {
            return XCTFail("expected .noChatTemplate, got \(e)")
        }
        XCTAssertEqual(mod, .llm)
        XCTAssertEqual(e.httpStatus, 400)
        XCTAssertEqual(e.code, "no_chat_template")
        XCTAssertEqual(e.type, "invalid_request_error")
        // Points the operator at the remediation, leaks no substrate path.
        XCTAssertTrue(e.message.lowercased().contains("chat template"))
        XCTAssertFalse(e.message.contains(secret))
        XCTAssertEqual(e.serverDetail.map { $0.contains(secret) }, true)
    }

    // Issue #6 — audio-upload decode faults map to cause-naming 400s, not
    // the catch-all 500 module_load_failed. Pure (no MLX/AVFoundation eval).
    func testAudioDecodeErrorsMapTo400() {
        let secret = "/private/var/folders/tmp/upload.caf"
        let bad = AudioDecode.DecodeError.open(secret)
            .athenaError(module: .transcription)
        XCTAssertEqual(bad.httpStatus, 400)
        XCTAssertEqual(bad.code, "invalid_audio")
        XCTAssertEqual(bad.type, "invalid_request_error")
        XCTAssertFalse(bad.message.contains(secret))  // NE7: no path leak
        XCTAssertEqual(bad.serverDetail?.contains(secret), true)

        XCTAssertEqual(
            AudioDecode.DecodeError.convert("eof").athenaError(module: .transcription).code,
            "invalid_audio")
        XCTAssertEqual(
            AudioDecode.DecodeError.converterInit.athenaError(module: .transcription).code,
            "audio_format_unsupported")

        let long = AudioDecode.DecodeError
            .tooLong(maxSamples: AudioDecode.sampleRate * 3600 * 4)
            .athenaError(module: .transcription)
        XCTAssertEqual(long.httpStatus, 400)
        XCTAssertEqual(long.code, "audio_too_long")
    }

    // The OpenAI `type` is derived from status: 4xx ⇒ invalid_request_error
    // (caller can fix), else server_error. Replaces the serve path's former
    // hardcoded `server_error`, which mislabeled client-caused 4xx faults.
    func testTypeDerivesFromStatus() {
        XCTAssertEqual(
            AthenaError.inputTooLong(
                module: .llm, tokens: 9, maxTokens: 1
            ).type,
            "invalid_request_error")
        XCTAssertEqual(
            AthenaError.modelNotAvailable(
                requested: "x", available: []
            ).type, "invalid_request_error")
        XCTAssertEqual(
            AthenaError.moduleLoadFailed(.llm, reason: "boom").type,
            "server_error")
        XCTAssertEqual(
            AthenaError.metalOutOfMemory(module: .llm, detail: "d").type,
            "server_error")
    }
}

/// Brief 4b — the prompt-cache cap is owned by the governor (config
/// default ¼ budget) and surfaced in the snapshot. Pure, CI-safe.
final class PromptCacheCapTests: XCTestCase {

    func testConfigDefaultsToQuarterBudget() {
        let c = GovernorConfig(totalBudgetBytes: 4_000)
        XCTAssertEqual(c.promptCacheCapBytes, 1_000)
        let c2 = GovernorConfig(
            totalBudgetBytes: 4_000, promptCacheCapBytes: 777)
        XCTAssertEqual(c2.promptCacheCapBytes, 777)
    }

    func testGovernorSnapshotExposesCap() async {
        let gov = MemoryGovernor(
            totalBudgetBytes: 8_000, promptCacheCapBytes: 2_500)
        let s = await gov.snapshot()
        XCTAssertEqual(s.promptCacheCapBytes, 2_500)
    }
}

/// Model load-failure error cases: which carry a model, and their codes.
final class ModelLoadErrorTests: XCTestCase {

    /// #241 item 3 — only a load failure that names its model carries one.
    func testFailedModelIsOnlyTheNamedLoadFailure() {
        let named = AthenaError.moduleLoadFailed(
            .textEmbedding, model: "bge", reason: "boom")
        XCTAssertEqual(named.failedModel, "bge")
        XCTAssertEqual(named.httpStatus, 500)
        XCTAssertEqual(named.message, "Module textEmbedding failed to load.")
        XCTAssertNil(
            AthenaError.moduleLoadFailed(.textEmbedding, reason: "slot lost")
                .failedModel)
        XCTAssertNil(
            AthenaError.inputTooLong(
                module: .textEmbedding, tokens: 1, maxTokens: 0
            ).failedModel)
    }

    func testUnsupportedEmbeddingModelIsA400WithItsOwnCode() {
        let e = AthenaError.unsupportedEmbeddingModel(
            model: "m", detail: "no model. key prefix")
        XCTAssertEqual(e.httpStatus, 400)
        XCTAssertEqual(e.code, "unsupported_embedding_model")
        XCTAssertTrue(e.message.contains("no model. key prefix"))
    }
}
