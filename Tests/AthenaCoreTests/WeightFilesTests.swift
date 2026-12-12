import AthenaCore
import AthenaTranscription
import Foundation
import XCTest

@testable import AthenaLLM

/// #247 + #250 — one definition of which weight files a Whisper checkpoint
/// may carry, shared by the loader, `verify` and the `pull` preflight.
final class WeightFilesTests: XCTestCase {
    private func writeSafetensors(to url: URL) throws {
        let header =
            #"{"__metadata__":{"format":"mlx"},"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#
        var data = Data()
        var len = UInt64(header.utf8.count).littleEndian
        withUnsafeBytes(of: &len) { data.append(contentsOf: $0) }
        data.append(contentsOf: Array(header.utf8))
        data.append(contentsOf: [0, 0, 0, 0])
        try data.write(to: url)
    }

    private func whisperDir(weights: [String]) throws -> URL {
        let d = FileManager.default.temporaryDirectory
            .appendingPathComponent("wf-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(
            at: d, withIntermediateDirectories: true)
        try Data(#"{"model_type":"whisper","n_vocab":51866}"#.utf8)
            .write(to: d.appendingPathComponent("config.json"))
        for w in weights { try writeSafetensors(to: d.appendingPathComponent(w)) }
        return d
    }

    // (a)
    func testModelSafetensorsResolvesForWhisper() throws {
        let d = try whisperDir(weights: ["model.safetensors"])
        defer { try? FileManager.default.removeItem(at: d) }
        XCTAssertEqual(
            WeightFiles.whisper(in: d)?.lastPathComponent, "model.safetensors")
    }

    func testWeightsSafetensorsStillResolvesAndWins() throws {
        let d = try whisperDir(weights: ["model.safetensors", "weights.safetensors"])
        defer { try? FileManager.default.removeItem(at: d) }
        XCTAssertEqual(
            WeightFiles.whisper(in: d)?.lastPathComponent, "weights.safetensors")
    }

    // (b)
    func testVerifyAndLoaderAgreeOnUnrelatedSafetensors() throws {
        let d = try whisperDir(weights: ["foo.safetensors"])
        defer { try? FileManager.default.removeItem(at: d) }
        XCTAssertNil(WeightFiles.whisper(in: d), "loader must reject foo.safetensors")
        let problems = ModelHealth.check(d)
        XCTAssertTrue(
            problems.contains { $0.contains("weights.safetensors") },
            "verify must reject what the loader rejects, got \(problems)")
    }

    func testVerifyAcceptsModelSafetensorsWhisper() throws {
        let d = try whisperDir(weights: ["model.safetensors"])
        defer { try? FileManager.default.removeItem(at: d) }
        XCTAssertFalse(
            ModelHealth.check(d).contains { $0.contains("safetensors") })
    }

    // (c)
    func testNpzOnlyListingIsUnloadableAndNamesTheFormat() {
        let files = ["config.json", "weights.npz", "README.md"]
        let problem = WeightFiles.listingProblem(
            files: files, modality: .transcription(.whisper))
        XCTAssertNotNil(problem)
        XCTAssertTrue(problem?.contains("weights.npz") == true)

        let support = ModelPreflight.applyListing(
            ModelSupport(
                modality: .transcription(.whisper), loadability: .loadable),
            files: files)
        guard case let .unsupported(reason, guidance) = support.loadability else {
            return XCTFail("expected unsupported, got \(support.loadability)")
        }
        XCTAssertTrue(reason.contains("weights.npz"))
        XCTAssertTrue(guidance.contains("weights.safetensors or model.safetensors"))
    }

    func testPullRefusesNpzOnlyRepoAndLeavesNoStoreEntry() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("wfstore-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        do {
            _ = try await ModelPull.pull(
                id: "org/whisper-npz", into: root,
                listFiles: { _, _ in ["config.json", "weights.npz"] },
                modality: { _, _ in nil })
            XCTFail("pull must refuse")
        } catch let e as ModelPull.PullError {
            XCTAssertTrue("\(e)".contains("weights.npz"))
        }
        let left =
            (try? FileManager.default.contentsOfDirectory(atPath: root.path)) ?? []
        XCTAssertTrue(left.isEmpty, "no store entry may remain, found \(left)")
    }

    func testGenericListingWithoutSafetensorsIsRejected() {
        XCTAssertNotNil(
            WeightFiles.listingProblem(
                files: ["config.json", "weights.npz"], modality: nil))
    }

    func testPullRefusesWhisperRepoWithOnlyUnrelatedSafetensors() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("wfstore-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        do {
            _ = try await ModelPull.pull(
                id: "org/whisper-foo", into: root,
                listFiles: { _, _ in ["config.json", "foo.safetensors"] },
                modality: { _, _ in .transcription(.whisper) })
            XCTFail("pull must refuse")
        } catch let e as ModelPull.PullError {
            XCTAssertTrue("\(e)".contains("weights.safetensors"))
            XCTAssertFalse(
                "\(e)".contains("*.safetensors weights only"),
                "must name the Whisper filename requirement, got \(e)")
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: root.path))
    }

    // (d)
    func testSafetensorsListingsAreAccepted() {
        XCTAssertNil(
            WeightFiles.listingProblem(
                files: ["config.json", "model.safetensors"],
                modality: .transcription(.whisper)))
        XCTAssertNil(
            WeightFiles.listingProblem(
                files: ["config.json", "weights.safetensors"],
                modality: .transcription(.whisper)))
        XCTAssertNil(
            WeightFiles.listingProblem(
                files: [
                    "config.json", "model-00001-of-00002.safetensors",
                    "model-00002-of-00002.safetensors",
                    "model.safetensors.index.json",
                ], modality: nil))
        XCTAssertNotNil(
            WeightFiles.listingProblem(
                files: ["config.json", "foo.safetensors"],
                modality: .transcription(.whisper)))
    }

    // (e)
    func testModuleLoadFailedBodyCarriesCauseInsideEnvelope() {
        let e = AthenaError.moduleLoadFailed(
            .transcription, reason: "whisper m: /secret/path",
            cause: "whisper: missing weights.safetensors")
        XCTAssertTrue(e.message.contains("missing weights.safetensors"))
        XCTAssertFalse(e.message.contains("/secret/path"))
        XCTAssertEqual(e.httpStatus, 500)
        XCTAssertEqual(e.code, "module_load_failed")
        XCTAssertEqual(e.type, "server_error")
    }

    func testClientMessageKeepsCauseWhenModelNamed() {
        let e = AthenaError.moduleLoadFailed(
            .transcription, model: "whisper-large-v3-fp16", reason: "/secret/path",
            cause: "whisper: missing weights.safetensors")
        let m = e.clientMessage
        XCTAssertEqual(
            m,
            "Module transcription failed to load model 'whisper-large-v3-fp16': "
                + "whisper: missing weights.safetensors")
        XCTAssertFalse(m.contains("/secret/path"))
        XCTAssertEqual(
            AthenaError.moduleLoadFailed(.llm, model: "m", reason: "x").clientMessage,
            "Module llm failed to load model 'm'.")
    }

    func testModuleLoadFailedWithoutCauseIsUnchanged() {
        XCTAssertEqual(
            AthenaError.moduleLoadFailed(.llm, reason: "x").message,
            "Module llm failed to load.")
    }
}

extension WeightFilesTests {
    func testBadConfigHasNoClientCauseButMissingFileDoes() {
        XCTAssertNil(WhisperLoader.LoadError.badConfig("keyNotFound(\"n_vocab\")").clientCause)
        XCTAssertEqual(
            WhisperLoader.LoadError.missingFile("weights.safetensors").clientCause,
            "whisper: missing weights.safetensors")
    }

    func testPruneKeepsWhisperDirsThatOnlyVerifyFlags() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("wfprune-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let fm = FileManager.default
        for name in ["foo-only", "sharded"] {
            let d = root.appendingPathComponent(name, isDirectory: true)
            try fm.createDirectory(at: d, withIntermediateDirectories: true)
            try Data(#"{"model_type":"whisper","n_vocab":51866}"#.utf8)
                .write(to: d.appendingPathComponent("config.json"))
        }
        try writeSafetensors(
            to: root.appendingPathComponent("foo-only/foo.safetensors"))
        try writeSafetensors(
            to: root.appendingPathComponent("sharded/model-00001-of-00002.safetensors"))
        try writeSafetensors(
            to: root.appendingPathComponent("sharded/model-00002-of-00002.safetensors"))
        try Data(
            #"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#
                .utf8
        ).write(to: root.appendingPathComponent("sharded/model.safetensors.index.json"))

        XCTAssertFalse(
            ModelHealth.check(root.appendingPathComponent("foo-only")).isEmpty,
            "verify still flags it")
        let r = try ModelStoreOps.prune(root: root, dryRun: false)
        XCTAssertTrue(r.victims.isEmpty, "prune must not newly select \(r.victims)")
        XCTAssertTrue(fm.fileExists(atPath: root.appendingPathComponent("foo-only").path))
        XCTAssertTrue(fm.fileExists(atPath: root.appendingPathComponent("sharded").path))
    }
}

extension WeightFilesTests {
    func testDetectRefusesWhisperDirWithoutLoaderWeightFile() throws {
        let d = try whisperDir(weights: ["foo.safetensors"])
        defer { try? FileManager.default.removeItem(at: d) }
        let s = ModelSupport.detect(in: d)
        XCTAssertEqual(s.modality, .transcription(.whisper))
        guard case let .unsupported(reason, guidance) = s.loadability else {
            return XCTFail("expected .unsupported, got \(s.loadability)")
        }
        for name in WeightFiles.whisperNames {
            XCTAssertTrue(reason.contains(name), reason)
            XCTAssertTrue(guidance.contains(name), guidance)
        }
        XCTAssertTrue(reason.contains("foo.safetensors"), reason)
    }

    func testDetectKeepsWhisperDirWithWeightsSafetensorsLoadable() throws {
        let d = try whisperDir(weights: ["weights.safetensors"])
        defer { try? FileManager.default.removeItem(at: d) }
        XCTAssertEqual(ModelSupport.detect(in: d).loadability, .loadable)
    }

    func testDetectWithUnknownListingLeavesWhisperVerdictToConfig() throws {
        let d = try whisperDir(weights: [])
        defer { try? FileManager.default.removeItem(at: d) }
        XCTAssertEqual(ModelSupport.detect(in: d, files: nil).loadability, .loadable)
        if case .loadable = ModelSupport.detect(in: d).loadability {
            XCTFail("a local dir with no weights must not classify .loadable")
        }
    }

    func testTranscriptionLoadOfWhisperWithoutLoaderWeightFileIs400() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("wfroute-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let d = try whisperDir(weights: ["foo.safetensors"])
        try Data(
            #"{"model_type":"whisper","n_mels":128,"n_audio_ctx":1500,"n_audio_state":1280,"n_audio_head":20,"n_audio_layer":32,"n_vocab":51866,"n_text_ctx":448,"n_text_state":1280,"n_text_head":20,"n_text_layer":4}"#
                .utf8
        ).write(to: d.appendingPathComponent("config.json"))
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try FileManager.default.moveItem(at: d, to: root.appendingPathComponent("whisper-foo"))

        let mod = MLXTranscriptionModule(modelStoreRoot: root)
        var thrown: (any Error)?
        do { try await mod.rebind(to: "whisper-foo") } catch { thrown = error }
        guard let thrown else { return XCTFail("load must refuse") }
        let e = AthenaError.classify(thrown, module: .transcription)
        XCTAssertEqual(e.httpStatus, 400, "\(e)")
        XCTAssertEqual(e.type, "invalid_request_error")
        XCTAssertEqual(e.code, "unsupported_transcription_arch")
        let msg = e.clientMessage
        XCTAssertTrue(msg.contains("whisper-foo"), msg)
        for name in WeightFiles.whisperNames { XCTAssertTrue(msg.contains(name), msg) }
        XCTAssertFalse(msg.contains("/"), "no paths or repo ids in a client body: \(msg)")
    }
}

extension WeightFilesTests {
    private actor Counter {
        var listings = 0
        var configs = 0
        func listed() { listings += 1 }
        func fetchedConfig() { configs += 1 }
    }

    private static let whisperSupport = ModelSupport(
        modality: .transcription(.whisper), loadability: .loadable)

    func testLocalPullFetchesListingAndConfigOnceAndMatchesCheckGuidance() async throws {
        let counter = Counter()
        let lister: ModelPull.FileLister = { _, _ in
            await counter.listed()
            return ["config.json", "weights.npz"]
        }
        let classify: ModelPreflight.Classifier = { _, _ in
            await counter.fetchedConfig()
            return Self.whisperSupport
        }
        let probe: ModelPull.ModalityProbe = { _, _ in
            await counter.fetchedConfig()
            return .transcription(.whisper)
        }
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("wfcount-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let verdict = try await ModelPreflight.inspect(
            id: "org/whisper-npz", listFiles: lister, classify: classify)
        guard case let .unsupported(reason, guidance) = verdict.support.loadability else {
            return XCTFail("check must refuse, got \(verdict.support.loadability)")
        }
        do {
            _ = try await ModelPull.pull(
                id: "org/whisper-npz", into: root, preflight: verdict,
                listFiles: lister, modality: probe)
            XCTFail("pull must refuse")
        } catch let ModelPull.PullError.noLoadableWeights(_, problem, pullGuidance) {
            XCTAssertEqual(problem, reason)
            XCTAssertEqual(pullGuidance, guidance)
        }
        let listings = await counter.listings
        let configs = await counter.configs
        XCTAssertEqual(listings, 1)
        XCTAssertEqual(configs, 1)
        XCTAssertFalse(FileManager.default.fileExists(atPath: root.path))
    }

    func testPullWithoutPreflightGivesCheckGuidanceForNpzOnlyWhisper() async throws {
        let files = ["config.json", "weights.npz"]
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("wfnpz-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let check = try await ModelPreflight.check(
            id: "org/whisper-npz", listFiles: { _, _ in files },
            classify: { _, _ in Self.whisperSupport })
        guard case let .unsupported(_, guidance) = check.loadability else {
            return XCTFail("check must refuse")
        }
        do {
            _ = try await ModelPull.pull(
                id: "org/whisper-npz", into: root, listFiles: { _, _ in files },
                modality: { _, _ in .transcription(.whisper) })
            XCTFail("pull must refuse")
        } catch let ModelPull.PullError.noLoadableWeights(_, _, pullGuidance) {
            XCTAssertEqual(pullGuidance, guidance)
            XCTAssertTrue(pullGuidance.contains("weights.safetensors"), pullGuidance)
        }
    }

    func testPullGivesGenericGuidanceForNpzOnlyNonWhisperRepo() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("wfgen-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        do {
            _ = try await ModelPull.pull(
                id: "org/llm-npz", into: root,
                listFiles: { _, _ in ["config.json", "weights.npz"] },
                modality: { _, _ in .llm })
            XCTFail("pull must refuse")
        } catch let ModelPull.PullError.noLoadableWeights(_, problem, guidance) {
            XCTAssertEqual(problem, "no *.safetensors weights; found weights.npz")
            XCTAssertEqual(guidance, WeightFiles.guidance(modality: .llm))
            XCTAssertTrue(guidance.contains("*.safetensors weights only"), guidance)
        }
    }

    func testWeightGateSkipsModalityProbeWhenAWhisperWeightFileIsListed() async {
        for files in [["config.json", "model.safetensors"], ["weights.safetensors"]] {
            let refusal = await ModelPull.weightRefusal(
                id: "x", files: files,
                modality: {
                    XCTFail("modality probe must not run for \(files)")
                    return nil
                })
            XCTAssertNil(refusal)
        }
    }

    func testCheckFallsBackToConfigVerdictWhenListingFails() async throws {
        struct Offline: Error {}
        let s = try await ModelPreflight.check(
            id: "org/whisper", listFiles: { _, _ in throw Offline() },
            classify: { _, _ in Self.whisperSupport })
        XCTAssertEqual(s, Self.whisperSupport)
        let v = try await ModelPreflight.inspect(
            id: "org/whisper", listFiles: { _, _ in throw Offline() },
            classify: { _, _ in Self.whisperSupport })
        XCTAssertNil(v.files)
    }

    func testCheckAppliesListingToClassifierVerdict() async throws {
        let s = try await ModelPreflight.check(
            id: "org/whisper", listFiles: { _, _ in ["config.json", "foo.safetensors"] },
            classify: { _, _ in Self.whisperSupport })
        guard case let .unsupported(reason, _) = s.loadability else {
            return XCTFail("expected .unsupported, got \(s.loadability)")
        }
        XCTAssertTrue(reason.contains("foo.safetensors"), reason)
    }
}

extension WeightFilesTests {
    func testNoLoadableWeightsEnvelope() {
        let e = ModelPull.PullError.noLoadableWeights(
            id: "org/m", problem: "no *.safetensors weights; found weights.npz",
            guidance: WeightFiles.guidance(modality: nil))
        let env = e.envelope
        XCTAssertEqual(env.type, "invalid_request_error")
        XCTAssertEqual(env.code, "no_loadable_weights")
        XCTAssertEqual(
            env.message,
            "pull refused: 'org/m' has no *.safetensors weights; found weights.npz; "
                + WeightFiles.guidance(modality: nil))
    }
}

extension WeightFilesTests {
    func testDetectRefusesWhisperDirWhoseWeightSymlinkDangles() throws {
        let d = try whisperDir(weights: [])
        defer { try? FileManager.default.removeItem(at: d) }
        try FileManager.default.createSymbolicLink(
            at: d.appendingPathComponent("weights.safetensors"),
            withDestinationURL: d.appendingPathComponent("gone/blob"))
        if case .loadable = ModelSupport.detect(in: d).loadability {
            XCTFail("a dangling weight symlink must not classify .loadable")
        }
    }

    func testPullListsItselfWhenPreflightListingFailed() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("wfnolist-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let verdict = ModelPreflight.Verdict(support: Self.whisperSupport, files: nil)
        do {
            _ = try await ModelPull.pull(
                id: "org/whisper-npz", into: root, preflight: verdict,
                listFiles: { _, _ in ["config.json", "weights.npz"] },
                modality: { _, _ in
                    XCTFail("the preflight modality must be reused")
                    return nil
                })
            XCTFail("pull must refuse")
        } catch let ModelPull.PullError.noLoadableWeights(_, _, guidance) {
            XCTAssertEqual(guidance, WeightFiles.guidance(modality: .transcription(.whisper)))
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: root.path))
    }

    func testParakeetLoadFailureNamesTheModel() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("wfpk-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let d = root.appendingPathComponent("parakeet-broken", isDirectory: true)
        try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        try Data(#"{"model_type":"parakeet_tdt","joint":{"vocabulary":["a"]}}"#.utf8)
            .write(to: d.appendingPathComponent("config.json"))
        let mod = MLXTranscriptionModule(modelStoreRoot: root)
        var thrown: (any Error)?
        do { try await mod.rebind(to: "parakeet-broken") } catch { thrown = error }
        let e = AthenaError.classify(try XCTUnwrap(thrown), module: .transcription)
        XCTAssertEqual(e.code, "module_load_failed", "\(e)")
        XCTAssertEqual(
            e.clientMessage, "Module transcription failed to load model 'parakeet-broken'.")
    }
}

extension WeightFilesTests {
    // #231 item 4 — a cold load admitted for a named model loads that model,
    // not the default: with two models and no default, the default is
    // ambiguous, so a load that ignored the reservation fails as ambiguous.
    func testTranscriptionColdLoadBindsReservedModel() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("wfres-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        for name in ["whisper-a", "whisper-b"] {
            let d = try whisperDir(weights: ["foo.safetensors"])
            try FileManager.default.moveItem(at: d, to: root.appendingPathComponent(name))
        }
        let mod = MLXTranscriptionModule(modelStoreRoot: root)

        var thrown: (any Error)?
        do {
            try await mod.load(
                reservation: MemoryReservation(
                    module: .transcription, bytes: 1, model: "whisper-b"))
        } catch { thrown = error }

        guard let thrown else { return XCTFail("the stand-in weights cannot load") }
        let e = AthenaError.classify(thrown, module: .transcription)
        XCTAssertEqual(e.code, "unsupported_transcription_arch", "\(e)")
        XCTAssertTrue(e.clientMessage.contains("whisper-b"), e.clientMessage)
    }
}

extension WeightFilesTests {
    // #217 — inside the gate, a transcription for a model the slot does not
    // hold throws the retryable sentinel instead of loading that model there.
    func testTranscriptionRefusesInGateSwap() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("wf217-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        for name in ["whisper-a", "whisper-b"] {
            let d = try whisperDir(weights: ["foo.safetensors"])
            try FileManager.default.moveItem(at: d, to: root.appendingPathComponent(name))
        }
        let mod = MLXTranscriptionModule(modelStoreRoot: root)

        do {
            _ = try await mod.transcribePCM(
                [], language: nil, wordTimestamps: false, requestedModel: "whisper-b")
            XCTFail("expected residentModelChanged")
        } catch let e as AthenaError {
            XCTAssertEqual(
                e,
                .residentModelChanged(
                    module: .transcription, requested: "whisper-b", resident: nil))
        }
    }
}
