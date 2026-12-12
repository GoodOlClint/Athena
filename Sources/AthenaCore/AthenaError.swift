import Foundation

/// Errors surfaced by the governor and module lifecycle. Each carries an HTTP
/// classification so the serve path never turns a memory-budget event into an
/// unhandled Metal abort — it becomes a classified 503 instead.
public enum AthenaError: Error, Sendable, Equatable {
    /// Admission was refused: the request would exceed the global budget and
    /// nothing evictable could be freed. Governed backpressure → 503.
    case memoryBudgetExceeded(requested: Int, available: Int, module: ModuleID)
    /// The model can never be admitted: its weights (plus, for the LLM, one
    /// request's KV headroom — the prompt-cache cap) exceed the whole budget,
    /// so no eviction helps. A client-correctable 400, refused before any load.
    case modelExceedsBudget(
        module: ModuleID, model: String?, weightBytes: Int, headroomBytes: Int,
        budgetBytes: Int)
    /// A module load failed in the substrate.
    /// `model`, when set, is the model whose load failed; only genuine load
    /// failures carry it, so the client message names it for those alone.
    /// `cause` is a client-safe, path-free reason shown in the response body;
    /// `reason` stays server-log only (NE7).
    case moduleLoadFailed(
        ModuleID, model: String? = nil, reason: String, cause: String? = nil)
    /// No module is registered under this id.
    case moduleNotRegistered(ModuleID)
    /// An MLX/Metal allocation failed (genuine device OOM, distinct
    /// from governed admission). Classified to 503 so the client sees
    /// retryable backpressure, never a bare 500 / process abort.
    case metalOutOfMemory(module: ModuleID?, detail: String)
    /// The request's prompt would need more KV/prompt-cache bytes than
    /// the governor-owned global cap allows. Governed 503 (refuse big
    /// contexts before they OOM the box), not a bare failure.
    case promptCacheCapExceeded(requestedBytes: Int, capBytes: Int)
    /// The audio exceeds a model's single-pass capacity (e.g. the
    /// offline diarizer's learned positional table). A client error
    /// (400) — split the audio into shorter segments — NOT a silent
    /// empty result.
    case audioTooLong(module: ModuleID, seconds: Double, maxSeconds: Double)
    /// The decoded audio is below the minimum meaningful length (0.1 s,
    /// matching OpenAI's Whisper API) — an accidental record+delete, a
    /// truncated capture, or near-silence. A client error (400), enforced once
    /// at the shared decode chokepoint so every audio route rejects it
    /// uniformly instead of a model conv driving a degenerate MLX op (which
    /// aborts the daemon process-wide).
    case audioTooShort(module: ModuleID, seconds: Double, minSeconds: Double)
    /// An uploaded video carries no audio track, so there is nothing to
    /// transcribe (ADR 022). A client error (400) — the file is fine, it just
    /// has no audio — not a decode failure or a silent empty transcript.
    case videoNoAudioTrack(module: ModuleID)
    /// A requested audio segment is empty/out-of-range or too short to
    /// yield any feature frame. A client error (400) — never a silent
    /// zero embedding.
    case audioSegmentInvalid(module: ModuleID, detail: String)
    /// The uploaded audio could not be read/decoded (malformed, corrupt, or
    /// truncated). A client error (400) — NOT a `moduleLoadFailed` 500: the
    /// module is fine, the upload is the fault. (issue #6)
    case invalidAudio(module: ModuleID, detail: String)
    /// The uploaded audio's container/codec is not decodable by the daemon
    /// (the AVFoundation converter could not be built for it). A client error
    /// (400) — re-encode to a supported format (e.g. WAV/FLAC/MP3/M4A). (issue #6)
    case audioFormatUnsupported(module: ModuleID, detail: String)
    /// Generation outlived the per-request inference deadline
    /// (`request_timeout_secs`) and was cancelled. A gateway timeout
    /// (504) so a runaway decode bounds the caller's wait (and frees the
    /// worker) instead of being capped only by `max_tokens`.
    case requestTimedOut(seconds: Int)
    /// The request named a model that is not in the configured/selectable
    /// set for its module (e.g. per-request embedding selection). A client
    /// error (400) — NEVER a silent fallback to a different model, which
    /// for embeddings would return wrong-dimension vectors, and never an
    /// arbitrary on-request download.
    case modelNotAvailable(requested: String, available: [String])
    /// A request omitted `model` for a module whose store holds MORE THAN ONE
    /// model of the class and no per-module default is configured (ADR 026).
    /// A client error (400) — there is no safe auto-pick, so name a `model=`
    /// (or set a default via `athena default --module <m> <id>`). NEVER a
    /// silent pick that would change as the store changes.
    case ambiguousModel(module: ModuleID, available: [String])
    /// A single embedding input exceeds the per-input token ceiling. A
    /// client error (400, OpenAI-style "maximum context length") — never
    /// a silently-truncated vector or an unbounded O(L²) forward pass
    /// (one oversized input would otherwise bypass the batch token
    /// budget via its own singleton bucket).
    case inputTooLong(module: ModuleID, tokens: Int, maxTokens: Int)
    /// A structured-output request (`response_format`/`json_schema`)
    /// could not be turned into an enforceable guide — the resident
    /// model's vocabulary can't be resolved, or the schema won't
    /// compile. A client error (400) — NEVER silently fall through to
    /// unconstrained output (the structured-output contract breach G4/NC2
    /// were meant to eliminate).
    case structuredOutputUnavailable(detail: String)
    /// The resident model loaded fine but has **no chat template**, so it
    /// cannot render a chat request (e.g. a converted *base* checkpoint such
    /// as `google/gemma-4-26B-A4B`, kept loadable by the vision-aware convert
    /// path but unable to chat). A client error (400) — NOT a `moduleLoadFailed`
    /// 500: the module loaded; the request/model shape is the fault. The
    /// substrate raises `TokenizerError.missingChatTemplate` at prompt-render
    /// time; the text factory silently falls back to plain formatting, so this
    /// only escapes on the VLM path. (issue #4)
    case noChatTemplate(module: ModuleID, detail: String)
    /// `athena convert` was handed a checkpoint whose model CLASS it does not
    /// handle. Convert is a generative/vision quantization pipeline; an
    /// embedding model is loaded in source precision by the serve path instead
    /// (ADR 016), so convert REDIRECTS rather than mis-routing it to the LLM
    /// factory (which would fail with an opaque `unsupportedModelType` /
    /// `keyNotFound`). Also covers a generative/vision `model_type` the
    /// substrate has no architecture for. A client error (400) — the action,
    /// not the daemon, is the fault.
    case unsupportedConvertClass(model: String, detected: String, guidance: String)

    /// The requested `/v1/audio/diarizations` `method` does not match the
    /// resident diarization model's backend (ADR 018) — e.g. `method=pyannote`
    /// with a Sortformer model, `method=sortformer` with a segmentation model,
    /// or an unrecognized method string. A client error (400): the request
    /// selected an incompatible method, the daemon is healthy. `reason` is
    /// client-safe.
    case diarizationMethodInvalid(method: String, reason: String)

    /// A wired-but-not-yet-built capability (a placeholder while a feature
    /// lands across stacked slices). 501 — the route exists, the engine does
    /// not yet. `feature` is client-safe.
    case notImplemented(feature: String)

    /// A transcription checkpoint the governed slot cannot load: neither a
    /// Whisper nor a Parakeet family model, or one of those families whose
    /// PACKAGING the loader requires is absent (a non-large-v3 Whisper vocab; a
    /// transformers-format Parakeet with no `joint.vocabulary`). A client/config
    /// fault (400) — the id is in the model store but unloadable — surfaced via the
    /// shared `ModelSupport` predicate as a cause-naming error instead of a deep
    /// loader 500 (ADR 020/021). `detail` names the structural requirement and
    /// is free of any model id / HF repo (ADR 021 D5). `model`/`detail` are
    /// client-safe.
    case unsupportedTranscriptionArch(model: String, detail: String)
    /// An embedding checkpoint in the store whose PACKAGING the loader cannot
    /// read (#205, ADR 021). A 400 naming the structural requirement, not a
    /// deep `keyNotFound` 500. `detail` is client-safe and repo-id-free.
    case unsupportedEmbeddingModel(model: String, detail: String)

    /// The resident model finished a successful load and decode, but its output
    /// held a tool call the substrate rejected and whose preview was truncated,
    /// so it cannot be returned as content. A model-output failure after a
    /// healthy load: 502 (the model is the upstream that answered badly), NOT
    /// `moduleLoadFailed`. Carries the reason and byte count only — never the
    /// model's text, which may hold argument values.
    case rejectedToolCall(reason: String, rawTextByteCount: Int)
    /// The client went away (disconnect cancelled the request task) before
    /// a response was ready. 499 is nginx's "client closed request": nobody
    /// reads the body, and it is not a server failure, so it is neither
    /// logged as one nor counted in the error metrics.
    case clientClosedRequest
    /// ADR 029 (#217) — inside the inference gate the slot held another model
    /// than the one the request was admitted for, so the module refused to
    /// swap without admission. Thrown before any work; the server re-runs the
    /// governed bind and retries (`MemoryGovernor.residentChangeRetries`), and
    /// only an exhausted retry reaches the client: 503 with `Retry-After`.
    case residentModelChanged(module: ModuleID, requested: String, resident: String?)
    /// The module's cold load outlived the request's wait budget
    /// (`cold_load_wait_secs`). 503 `module_loading` with `Retry-After: 5`,
    /// the same answer as a cold request that times out.
    case moduleLoading(ModuleID)

    /// HTTP status the serve path should return for this error.
    public var httpStatus: Int {
        switch self {
        case .memoryBudgetExceeded: return 503
        case .modelExceedsBudget: return 400
        case .moduleLoadFailed: return 500
        case .moduleNotRegistered: return 404
        case .metalOutOfMemory: return 503
        case .promptCacheCapExceeded: return 503
        case .audioTooLong: return 400
        case .audioTooShort: return 400
        case .videoNoAudioTrack: return 400
        case .audioSegmentInvalid: return 400
        case .invalidAudio: return 400
        case .audioFormatUnsupported: return 400
        case .requestTimedOut: return 504
        case .modelNotAvailable: return 400
        case .ambiguousModel: return 400
        case .inputTooLong: return 400
        case .structuredOutputUnavailable: return 400
        case .noChatTemplate: return 400
        case .unsupportedConvertClass: return 400
        case .diarizationMethodInvalid: return 400
        case .notImplemented: return 501
        case .unsupportedTranscriptionArch: return 400
        case .rejectedToolCall: return 502
        case .clientClosedRequest: return 499
        case .unsupportedEmbeddingModel: return 400
        case .residentModelChanged: return 503
        case .moduleLoading: return 503
        }
    }

    /// OpenAI-style error `type`: `invalid_request_error` for any 4xx
    /// (the caller can fix it), `server_error` otherwise. Replaces the
    /// hardcoded `server_error` the serve path used to attach to every
    /// classified error — which mislabeled client-caused 4xx faults.
    public var type: String {
        httpStatus < 500 ? "invalid_request_error" : "server_error"
    }

    /// Stable machine-readable code (OpenAI-style error `code`).
    public var code: String {
        switch self {
        case .memoryBudgetExceeded: return "memory_budget_exceeded"
        case .modelExceedsBudget: return "model_exceeds_memory_budget"
        case .moduleLoadFailed: return "module_load_failed"
        case .moduleNotRegistered: return "module_not_registered"
        case .metalOutOfMemory: return "metal_oom"
        case .promptCacheCapExceeded: return "prompt_cache_cap_exceeded"
        case .audioTooLong: return "audio_too_long"
        case .audioTooShort: return "audio_too_short"
        case .videoNoAudioTrack: return "video_no_audio_track"
        case .audioSegmentInvalid: return "audio_segment_invalid"
        case .invalidAudio: return "invalid_audio"
        case .audioFormatUnsupported: return "audio_format_unsupported"
        case .requestTimedOut: return "inference_timeout"
        case .modelNotAvailable: return "model_not_available"
        case .ambiguousModel: return "ambiguous_model"
        case .inputTooLong: return "input_too_long"
        case .structuredOutputUnavailable: return "structured_output_unavailable"
        case .noChatTemplate: return "no_chat_template"
        case .unsupportedConvertClass: return "unsupported_convert_class"
        case .diarizationMethodInvalid: return "invalid_method"
        case .notImplemented: return "not_implemented"
        case .unsupportedTranscriptionArch: return "unsupported_transcription_arch"
        case .rejectedToolCall: return "rejected_tool_call"
        case .clientClosedRequest: return "client_closed_request"
        case .unsupportedEmbeddingModel: return "unsupported_embedding_model"
        case .residentModelChanged: return "model_contended"
        case .moduleLoading: return "module_loading"
        }
    }

    public var message: String {
        switch self {
        case let .memoryBudgetExceeded(requested, available, module):
            return "Insufficient governed memory for \(module.rawValue): "
                + "requested \(requested) B, \(available) B available after eviction."
        case let .modelExceedsBudget(module, model, weights, headroom, budget):
            let kv =
                headroom > 0
                ? " plus \(headroom) B KV headroom (prompt_cache_cap_bytes)" : ""
            return "Model \(model ?? module.rawValue) needs \(weights) B of weights"
                + "\(kv), more than the \(budget) B memory budget; it can never "
                + "be loaded. Raise budget_bytes or choose a smaller model."
        case let .moduleLoadFailed(module, _, _, cause):
            // NE7: the substrate `reason` (filesystem paths, repo ids,
            // internal state) is for the server log only — see
            // `serverDetail`. Only the explicit path-free `cause` is shown.
            return "Module \(module.rawValue) failed to load"
                + (cause.map { ": \($0)" } ?? ".")
        case let .moduleNotRegistered(module):
            return "No module registered for \(module.rawValue)."
        case let .metalOutOfMemory(module, _):
            let who = module.map { " for \($0.rawValue)" } ?? ""
            return "Metal/MLX out of memory\(who)."
        case let .promptCacheCapExceeded(requested, cap):
            return "Prompt too large for the governed prompt-cache "
                + "cap: needs ~\(requested) B, cap \(cap) B."
        case let .audioTooLong(module, seconds, maxSeconds):
            return String(
                format:
                    "Audio (%.0fs) exceeds the %@ model's single-pass "
                    + "limit of ~%.0fs. Split it into shorter segments "
                    + "and submit them separately.",
                seconds, module.rawValue, maxSeconds)
        case let .audioTooShort(module, seconds, minSeconds):
            return String(
                format:
                    "Audio (%.2fs) for %@ is below the %.2fs minimum. Supply a "
                    + "longer recording.",
                seconds, module.rawValue, minSeconds)
        case let .videoNoAudioTrack(module):
            return "The uploaded video has no audio track for \(module.rawValue)"
                + " — there is nothing to transcribe."
        case let .audioSegmentInvalid(module, detail):
            return "Invalid audio segment for \(module.rawValue): \(detail)"
        case .invalidAudio:
            // NE7: the substrate/AVFoundation detail (which can carry the
            // temp file path) goes to `serverDetail`, not the client body.
            return "The uploaded audio could not be decoded — it is "
                + "malformed, corrupt, or truncated. Re-export it and try "
                + "again."
        case .audioFormatUnsupported:
            return "The uploaded audio's format or codec is not supported. "
                + "Re-encode it to WAV, FLAC, MP3, or M4A and try again."
        case let .requestTimedOut(seconds):
            return "Inference exceeded the \(seconds)s request timeout "
                + "and was cancelled."
        case let .modelNotAvailable(requested, available):
            if available.isEmpty {
                // ADR 026 — availability IS the model store. The most common
                // cause is a fresh install with no model of this class pulled.
                // Point the operator at `pull` directly instead of an empty
                // list (the retired allowlist no longer needs an `add`).
                return "Model '\(requested)' is not available — the "
                    + "model store has no models for this module. "
                    + "Run `athena pull <id>` to fetch one (then optionally "
                    + "`athena default --module <m> <id>` to make it the "
                    + "default)."
            }
            // M46.4 — dedupe case-divergent names at display time so a 400
            // doesn't list `foo-4b` AND `foo-4B` as two separate "Available
            // models" when the case-insensitive store-identity lookup treats
            // them as the same model anyway.
            return "Model '\(requested)' is not available. Available "
                + "models: "
                + "\(available.dedupedCaseInsensitive().joined(separator: ", "))."
        case let .ambiguousModel(module, available):
            return "No model specified for \(module.rawValue) and the store "
                + "holds more than one (\(available.dedupedCaseInsensitive().joined(separator: ", "))). "
                + "Name a `model` in the request, or set a default with "
                + "`athena default --module \(module.rawValue) <id>`."
        case let .inputTooLong(module, tokens, maxTokens):
            return "Input for \(module.rawValue) is \(tokens) tokens, "
                + "above the \(maxTokens)-token per-input maximum. "
                + "Shorten the input or split it into multiple requests."
        case let .structuredOutputUnavailable(detail):
            return "Structured output could not be enforced for this "
                + "request: \(detail)."
        case .noChatTemplate:
            // NE7: keep the client body stable and detail-free; the
            // substrate reason goes to `serverDetail`/the log.
            return "The loaded model has no chat template, so it cannot "
                + "serve chat. Use an instruct checkpoint (e.g. an `-it` "
                + "variant) or a model that ships a chat template."
        case let .unsupportedConvertClass(model, detected, guidance):
            return "Cannot convert '\(model)': detected model class "
                + "'\(detected)', which `athena convert` does not handle. "
                + guidance
        case let .diarizationMethodInvalid(method, reason):
            return "Diarization method '\(method)' cannot be used: \(reason)."
        case let .notImplemented(feature):
            return "\(feature) is not yet available."
        case let .unsupportedTranscriptionArch(model, detail):
            // Modality-neutral since ADR 020 (Whisper AND Parakeet are
            // served); the cause-naming `detail` carries the structural
            // requirement the checkpoint fails (ADR 021).
            return "Transcription model '\(model)' cannot be loaded: \(detail)."
        case let .rejectedToolCall(reason, byteCount):
            return "The model produced a tool call that could not be used "
                + "(\(reason), \(byteCount) bytes). Retry the request."
        case .clientClosedRequest:
            return "The client closed the request before it completed."
        case let .unsupportedEmbeddingModel(model, detail):
            return "Embedding model '\(model)' cannot be loaded: \(detail)."
        case let .residentModelChanged(module, requested, _):
            return "The \(module.rawValue) slot kept switching away from "
                + "model '\(requested)' under concurrent requests for other "
                + "models. Retry shortly."
        case let .moduleLoading(module):
            return "module \(module.rawValue) is loading; retry shortly"
        }
    }

    /// Seconds for a `Retry-After` header, for the errors a client should
    /// retry after a pause.
    public var retryAfterSeconds: Int? {
        switch self {
        case .residentModelChanged: return 1
        case .moduleLoading: return 5
        default: return nil
        }
    }

    /// The model a `moduleLoadFailed` names, if any.
    public var failedModel: String? {
        if case let .moduleLoadFailed(_, model, _, _) = self { return model }
        return nil
    }

    /// The client body text: a load failure that names its model names it,
    /// followed by the safe `cause` when there is one.
    public var clientMessage: String {
        if case .moduleLoadFailed(let module, let model?, _, let cause) = self, !model.isEmpty {
            return "Module \(module.rawValue) failed to load model '\(model)'"
                + (cause.map { ": \($0)" } ?? ".")
        }
        return message
    }

    /// Full, potentially-sensitive detail (substrate paths, repo ids,
    /// internal state) for the SERVER LOG ONLY — never the client body.
    /// nil when `message` is already safe to return verbatim (NE7).
    public var serverDetail: String? {
        switch self {
        case let .moduleLoadFailed(_, _, reason, _): return reason
        case let .metalOutOfMemory(_, detail): return detail
        case let .noChatTemplate(_, detail): return detail
        case let .invalidAudio(_, detail): return detail
        case let .audioFormatUnsupported(_, detail): return detail
        case let .rejectedToolCall(reason, byteCount):
            return "reason=\(reason) raw_bytes=\(byteCount)"
        case let .residentModelChanged(_, requested, resident):
            return "requested=\(requested) resident=\(resident ?? "-")"
        default: return nil
        }
    }

    /// Does `error` look like the substrate's "no chat template" condition
    /// (`MLXLMCommon.TokenizerError.missingChatTemplate`)? Matched by string
    /// so `AthenaCore` stays MLX-free (same approach as `isMetalOOM`). The
    /// case's `String(describing:)` is `missingChatTemplate`; its
    /// `errorDescription` is "This tokenizer does not have a chat template."
    public static func isMissingChatTemplate(_ error: any Error) -> Bool {
        if error is AthenaError { return false }
        let s = String(describing: error).lowercased()
        return s.contains("missingchattemplate")
            || s.contains("does not have a chat template")
    }

    /// Does `error` look like the substrate factory's "no architecture for
    /// this model_type" condition? The LLM/VLM factories raise
    /// `unsupportedModelType("…")` when no registered architecture claims the
    /// checkpoint's `model_type`; the weight loader raises `keyNotFound` when a
    /// plausible-but-wrong architecture was picked (the convert mis-route ADR
    /// 016 fixes). Matched by string so `AthenaCore` stays MLX-free.
    public static func looksLikeUnsupportedArch(_ error: any Error) -> Bool {
        if error is AthenaError { return false }
        let s = String(describing: error).lowercased()
        return s.contains("unsupportedmodeltype")
            || s.contains("keynotfound")
    }

    /// Does `error` look like a genuine MLX/Metal allocation failure
    /// (vs. governed admission, which is `memoryBudgetExceeded`)?
    /// Substring match on the substrate/Metal failure vocabulary —
    /// focused to avoid matching incidental "metal" text.
    public static func isMetalOOM(_ error: any Error) -> Bool {
        if error is AthenaError { return false }
        return isMetalOOMMessage(String(describing: error))
    }

    /// ADR 030 Part 2 (WP2) — the same needle match against a **raw message
    /// string**, for the global `MLX.setErrorHandler` (which receives a C string
    /// on MLX's worker thread, not a Swift `Error`). Keeping one needle set here
    /// means the handler's degrade decision can't drift from `classify`'s 503
    /// routing.
    public static func isMetalOOMMessage(_ message: String) -> Bool {
        let s = message.lowercased()
        let needles = [
            "out of memory", "insufficient memory",
            "failed to allocate", "cannot allocate",
            "metal allocation", "mtlbuffer", "newbufferwithlength",
            "[metal] out", "vm_allocate",
            // The canonical MLX device-allocator failure: `[metal::malloc]
            // Attempting to allocate N bytes which is greater than the maximum
            // allowed buffer size of M`. None of the above substrings match it.
            "metal::malloc", "maximum allowed buffer size",
        ]
        return needles.contains { s.contains($0) }
    }

    /// Map an arbitrary thrown error to a classified `AthenaError`:
    /// pass through existing ones, route Metal OOM to the 503 case,
    /// else a 500 `moduleLoadFailed` (the generic substrate failure).
    public static func classify(
        _ error: any Error, module: ModuleID?
    ) -> AthenaError {
        if let a = error as? AthenaError { return a }
        if error is CancellationError { return .clientClosedRequest }
        if isMetalOOM(error) {
            return .metalOutOfMemory(
                module: module, detail: String(describing: error))
        }
        if isMissingChatTemplate(error) {
            // The module loaded; the model just can't chat (no template).
            // A 400 client error, not the generic 500 moduleLoadFailed.
            return .noChatTemplate(
                module: module ?? .llm, detail: String(describing: error))
        }
        return .moduleLoadFailed(
            module ?? .llm, reason: String(describing: error))
    }
}
