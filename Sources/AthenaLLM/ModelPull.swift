import AthenaCore
import Foundation
import HuggingFace
import MLXHuggingFace
import MLXLMCommon

/// Fetch an HF repo snapshot and link it into the model store as
/// `storeRoot/<name>`, so `serve --model <name>` and `athena list`
/// pick it up without a multi-GB copy. M6-cli-3.
public enum ModelPull {
    /// A pull refused before any download or store write.
    public enum PullError: Error, LocalizedError {
        case noLoadableWeights(id: String, problem: String, guidance: String)
        public var errorDescription: String? {
            switch self {
            case let .noLoadableWeights(id, problem, guidance):
                return "'\(id)' has \(problem); \(guidance)"
            }
        }

        /// The `{message,type,code}` the daemon's pull surfaces return; the
        /// `invalid_request_error` type is what makes `/ui/api/model_pull`
        /// answer 400.
        public var envelope: (message: String, type: String, code: String) {
            switch self {
            case .noLoadableWeights:
                return (
                    "pull refused: \(ModelPull.friendlyError(self))", "invalid_request_error",
                    "no_loadable_weights"
                )
            }
        }
    }

    /// Repo-relative file paths of `id`; the default asks the Hub.
    public typealias FileLister =
        @Sendable (_ id: String, _ revision: String?) async throws -> [String]

    /// The checkpoint's modality, or nil when it cannot be determined.
    public typealias ModalityProbe =
        @Sendable (_ id: String, _ revision: String?) async -> ModelModality?

    public static let hubModality: ModalityProbe = { id, revision in
        try? await ModelPreflight.classify(id: id, revision: revision).modality
    }

    public static let hubFileLister: FileLister = { id, revision in
        guard let repo = HuggingFace.Repo.ID(rawValue: id) else {
            throw ModelStoreOps.OpError.invalidName(id)
        }
        return try await hubListing(
            HuggingFace.HubClient(session: AthenaProxy.proxiedURLSession()),
            repo: repo, revision: revision)
    }

    private static func hubListing(
        _ client: HuggingFace.HubClient, repo: HuggingFace.Repo.ID, revision: String?
    ) async throws -> [String] {
        try await client.listFiles(in: repo, revision: revision ?? "main")
            .filter { $0.type == .file }.map(\.path)
    }

    /// Why `files` carries no weights the checkpoint's loader opens, or nil.
    /// The modality is asked for only when the listing lacks a Whisper
    /// weight file, the one case where it changes the answer.
    static func weightRefusal(
        id: String, files: [String], modality: () async -> ModelModality?
    ) async -> PullError? {
        guard
            WeightFiles.listingProblem(
                files: files, modality: .transcription(.whisper)) != nil
        else { return nil }
        let probed = await modality()
        guard let problem = WeightFiles.listingProblem(files: files, modality: probed)
        else { return nil }
        return .noLoadableWeights(
            id: id, problem: problem, guidance: WeightFiles.guidance(modality: probed))
    }

    /// `progress` (0…1 download fraction) is optional — default nil
    /// keeps the daemon/queue callers unchanged; the CLI passes a
    /// renderer.
    ///
    /// A dropped/stalled connection on a multi-GB fetch is the common
    /// failure, so transient network errors are retried with backoff
    /// rather than aborting the whole pull. The Hub cache skips files
    /// already fully downloaded, so each retry resumes at file
    /// granularity — completed shards are never re-fetched. (An
    /// interrupted file still restarts; true byte-level resume needs the
    /// substrate to persist the partial.) `onRetry` lets the caller
    /// surface the wait; the daemon/queue path passes nil. A caller that
    /// already ran `ModelPreflight.inspect` passes its `preflight` verdict,
    /// and the weight gate reuses that listing and modality instead of
    /// fetching them again.
    public static func pull(
        id: String, revision: String? = nil, into storeRoot: URL,
        preflight: ModelPreflight.Verdict? = nil,
        progress: (@Sendable (ModelOpProgress) -> Void)? = nil,
        maxAttempts: Int = 5,
        listFiles: FileLister? = nil,
        modality: ModalityProbe = ModelPull.hubModality,
        onRetry: (
            @Sendable (
                _ attempt: Int, _ maxAttempts: Int,
                _ error: any Error
            ) -> Void
        )? = nil
    ) async throws -> URL {
        var attempt = 1
        let snapshot: URL
        // Bypass the `#hubDownloader` macro (its MLXLMCommon.Downloader protocol
        // pins the single-`Progress` shape) and call HubClient.downloadSnapshot
        // directly so the fork's optional per-file handler surfaces one row per
        // shard (audit §2). No substrate edit — the client is ours to construct.
        let client = HuggingFace.HubClient(
            session: AthenaProxy.proxiedURLSession())
        guard let repo = HuggingFace.Repo.ID(rawValue: id) else {
            throw ModelStoreOps.OpError.invalidName(id)
        }
        // Best-effort: a listing failure (offline/gated) is left to the download
        // below, which has its own retry and error reporting.
        let files: [String]?
        if let known = preflight?.files {
            files = known
        } else if let listFiles {
            files = try? await listFiles(id, revision)
        } else {
            files = try? await hubListing(client, repo: repo, revision: revision)
        }
        if let files,
            let refusal = await weightRefusal(
                id: id, files: files,
                modality: {
                    if let preflight { return preflight.support.modality }
                    return await modality(id, revision)
                })
        {
            throw refusal
        }
        while true {
            do {
                snapshot = try await client.downloadSnapshot(
                    of: repo, kind: .model,
                    revision: revision ?? "main",
                    matching: [
                        "*.json", "*.safetensors", "*.txt", "*.jinja",
                        "tokenizer*", "*.model",
                    ],
                    progressHandler: { p in
                        progress?(
                            .download(
                                fraction: p.fractionCompleted,
                                bytes: p.completedUnitCount,
                                total: p.totalUnitCount))
                    },
                    fileProgressHandler: { files in
                        let n = files.count
                        for (i, f) in files.enumerated() {
                            // The hub client publishes a fraction plus the size
                            // the repo declared; bytes transferred is ours to
                            // derive, and is unknown when the repo declares no
                            // size (0 total ⇒ the renderer shows no ratio).
                            let total = f.sizeBytes ?? 0
                            let clampedFraction = min(max(f.fractionCompleted, 0), 1)
                            let bytes = Int64(clampedFraction * Double(total))
                            progress?(
                                .file(
                                    name: (f.path as NSString).lastPathComponent,
                                    index: i + 1, count: n,
                                    bytes: bytes,
                                    total: total,
                                    done: f.fractionCompleted >= 1.0))
                        }
                    })
                break
            } catch {
                guard attempt < maxAttempts,
                    isTransientNetworkError(error)
                else { throw error }
                onRetry?(attempt, maxAttempts, error)
                // Exponential backoff capped at 30s: 2, 4, 8, 16, 30…
                let secs = min(30.0, pow(2.0, Double(attempt)))
                try? await Task.sleep(for: .seconds(secs))
                attempt += 1
            }
        }

        let name = id.split(separator: "/").last.map(String.init) ?? id
        // C5: an id whose last path component is `..` (e.g. `org/..`)
        // would make `dest` the store root's PARENT and the `removeItem`
        // below would wipe it. Reject anything that isn't a bare child name.
        guard ModelStoreOps.isValidName(name) else {
            throw ModelStoreOps.OpError.invalidName(name)
        }
        try FileManager.default.createDirectory(
            at: storeRoot, withIntermediateDirectories: true)
        let dest = storeRoot.appendingPathComponent(
            name, isDirectory: true)
        try? FileManager.default.removeItem(at: dest)
        try FileManager.default.createSymbolicLink(
            at: dest, withDestinationURL: snapshot)
        return dest
    }

    /// A retryable network blip (vs. a terminal error like 401/404 or a
    /// full disk). Matches the `NSURLErrorDomain` codes a flaky link
    /// produces — connection lost, timeout, no route, DNS, TLS reset —
    /// so a momentary drop self-heals instead of aborting a long fetch.
    public static func isTransientNetworkError(_ error: any Error) -> Bool {
        let ns = error as NSError
        guard ns.domain == NSURLErrorDomain else { return false }
        switch ns.code {
        case NSURLErrorTimedOut,
            NSURLErrorNetworkConnectionLost,
            NSURLErrorNotConnectedToInternet,
            NSURLErrorCannotConnectToHost,
            NSURLErrorCannotFindHost,
            NSURLErrorDNSLookupFailed,
            NSURLErrorResourceUnavailable,
            NSURLErrorSecureConnectionFailed,
            NSURLErrorHTTPTooManyRedirects:
            return true
        default:
            return false
        }
    }

    /// Concise, human-readable rendering of a pull failure for the CLI.
    /// `NSError`'s full `description` dumps the signed CDN URL + resume
    /// blob (hundreds of unreadable chars); the localized description is
    /// the one sentence a human needs ("The network connection was
    /// lost.").
    public static func friendlyError(_ error: any Error) -> String {
        (error as NSError).localizedDescription
    }
}
