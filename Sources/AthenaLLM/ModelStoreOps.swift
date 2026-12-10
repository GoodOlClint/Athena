import AthenaCore
import Foundation

/// Pure model-store filesystem operations (M16.2), shared by the
/// `athena` CLI (`list`/`show`/`rm`/`cp`) and the native HTTP
/// `/api/models*` handlers — one implementation, no duplication.
/// Foundation-only, no MLX/model load. Long-running fetch/convert
/// (`pull`/`convert`) live elsewhere and are queue-dispatched (M16.3).
public enum ModelStoreOps {
    public struct Entry: Sendable {
        public let name: String
        public let bytes: Int
        public let modified: Date
        // Typed listing (audit §4) — the ModelSupport verdict projected to the
        // wire, plus the fused-MTP attribute bit. Classification reads the
        // config and the entry's file names (+ a weight-index peek for fused
        // MTP), so this is strictly cheaper
        // than one model resolution (ModelSupport already runs store-wide there).
        public let modality: String
        public let engine: String?
        public let loadability: String
        public let draft: Bool
        public let fusedMTP: Bool

        public init(
            name: String, bytes: Int, modified: Date,
            modality: String = "unsupported", engine: String? = nil,
            loadability: String = "unsupported", draft: Bool = false,
            fusedMTP: Bool = false
        ) {
            self.name = name
            self.bytes = bytes
            self.modified = modified
            self.modality = modality
            self.engine = engine
            self.loadability = loadability
            self.draft = draft
            self.fusedMTP = fusedMTP
        }
    }

    public struct Detail: Sendable {
        public let name: String
        public let path: String
        public let bytes: Int
        /// Raw `config.json` bytes (the caller parses/embeds it).
        public let configJSON: Data
        /// A16 (M69.1) — the model directory's mtime, stat'd for THIS entry
        /// so a single-model retrieve (`/v1/models/:id`) doesn't re-`list()`
        /// (stat-walk) the whole store just to find one `modified` time.
        public let modified: Date
    }

    public enum OpError: Error, CustomStringConvertible {
        case invalidName(String)
        case notFound(String)
        case exists(String)
        case io(String)
        public var description: String {
            switch self {
            case .invalidName(let n): return "invalid model name '\(n)'"
            case .notFound(let n): return "no model '\(n)'"
            case .exists(let n): return "'\(n)' already exists"
            case .io(let m): return m
            }
        }
    }

    /// Sum of `*.safetensors` bytes, resolving symlinks. `pull` links a
    /// model dir to the HF cache `snapshots/<hash>/` whose entries are
    /// themselves symlinks into `blobs/`; the link's own size is ~0, so
    /// both the dir and each file must be symlink-resolved.
    public static func safetensorsSize(_ dir: URL) -> Int {
        let real = dir.resolvingSymlinksInPath()
        let entries =
            (try? FileManager.default.contentsOfDirectory(
                at: real, includingPropertiesForKeys: nil)) ?? []
        return
            entries
            .filter { $0.pathExtension == "safetensors" }
            .reduce(0) {
                let f = $1.resolvingSymlinksInPath()
                let s =
                    (try? f.resourceValues(forKeys: [.fileSizeKey]))?
                    .fileSize ?? 0
                return $0 + s
            }
    }

    public static func humanBytes(_ n: Int) -> String {
        let u = ["B", "KB", "MB", "GB", "TB"]
        var v = Double(n), i = 0
        while v >= 1024, i < u.count - 1 { v /= 1024; i += 1 }
        return String(format: i == 0 ? "%.0f %@" : "%.1f %@", v, u[i])
    }

    /// Reject anything that isn't a bare child of the store root (no
    /// path traversal / absolute escape).
    public static func isValidName(_ name: String) -> Bool {
        !name.isEmpty && !name.contains("/") && name != ".."
            && name != "."
    }

    /// Models in the store (a child dir with a `config.json`), sorted
    /// by name. Empty if the store dir is absent.
    public static func list(root: URL) -> [Entry] {
        let fm = FileManager.default
        guard
            let entries = try? fm.contentsOfDirectory(
                at: root,
                includingPropertiesForKeys: [
                    .isDirectoryKey, .contentModificationDateKey,
                ])
        else { return [] }
        var rows: [Entry] = []
        for dir in entries {
            let cfg = dir.appendingPathComponent("config.json")
            guard fm.fileExists(atPath: cfg.path) else { continue }
            let mod =
                (try? dir.resourceValues(forKeys: [
                    .contentModificationDateKey
                ]))?.contentModificationDate ?? .distantPast
            let support = ModelSupport.detect(in: dir)
            let fused =
                support.modality == .llm
                && MTPCheckpoint.hasFusedMTP(in: dir)
            rows.append(
                Entry(
                    name: dir.lastPathComponent,
                    bytes: safetensorsSize(dir), modified: mod,
                    modality: support.wireModality,
                    engine: support.wireEngine,
                    loadability: support.wireLoadability,
                    draft: support.isDraft, fusedMTP: fused))
        }
        return rows.sorted { $0.name < $1.name }
    }

    /// A single model's path/size/config, or nil if it has no
    /// readable `config.json` under the store root.
    public static func show(root: URL, name: String) -> Detail? {
        guard isValidName(name) else { return nil }
        let dir = root.appendingPathComponent(
            name, isDirectory: true)
        let cfg = dir.appendingPathComponent("config.json")
        guard let data = try? Data(contentsOf: cfg) else {
            return nil
        }
        // A16 — stat this one directory's mtime (matches `list`'s per-entry
        // `contentModificationDate`) instead of leaving the caller to walk
        // the whole store for it.
        let mod =
            (try? dir.resourceValues(forKeys: [.contentModificationDateKey]))?
            .contentModificationDate ?? .distantPast
        return Detail(
            name: name, path: dir.path,
            bytes: safetensorsSize(dir), configJSON: data, modified: mod)
    }

    /// A store entry that LOOKS like a model but can't actually load.
    public struct BrokenStoreEntry: Sendable {
        public let name: String
        public let problems: [String]
    }

    /// M69 operability — every store entry that looks like a model (a `pull`
    /// symlink, or a model-shaped directory) but is missing the bytes an
    /// inference load needs (`config.json` + at least one `*.safetensors`).
    /// The headline case is a `pull`-created symlink whose Hugging Face cache
    /// target was pruned independently: the entry still sits in the store but
    /// every request 500s with `module_load_failed` at REQUEST time — never
    /// caught at startup, by `ls`/`show` (which silently drop it), or before
    /// now by `doctor`. Architecture-agnostic on purpose (only config + a
    /// weight shard, no tokenizer), so it doesn't false-positive on
    /// whisper/diarization/speaker/embedding entries that ship no tokenizer.
    /// Healthy/complete entries are omitted.
    public static func brokenEntries(root: URL) -> [BrokenStoreEntry] {
        let fm = FileManager.default
        guard
            let children = try? fm.contentsOfDirectory(
                at: root, includingPropertiesForKeys: [.isSymbolicLinkKey])
        else { return [] }
        var out: [BrokenStoreEntry] = []
        for child in children {
            let name = child.lastPathComponent
            if name.hasPrefix(".") { continue }
            let isSymlink =
                (try? child.resourceValues(forKeys: [.isSymbolicLinkKey]))?
                .isSymbolicLink ?? false
            guard looksLikeModel(child, isSymlink: isSymlink) else { continue }
            let dir = child.resolvingSymlinksInPath()
            var isDir: ObjCBool = false
            guard
                fm.fileExists(atPath: dir.path, isDirectory: &isDir),
                isDir.boolValue
            else {
                let tgt =
                    (try? fm.destinationOfSymbolicLink(atPath: child.path))
                    .map { " → \($0)" } ?? ""
                out.append(
                    BrokenStoreEntry(
                        name: name,
                        problems: ["dangling symlink\(tgt) (target missing)"]))
                continue
            }
            var problems: [String] = []
            if !fm.fileExists(
                atPath: dir.appendingPathComponent("config.json").path)
            {
                problems.append("no config.json")
            }
            let hasWeights =
                ((try? fm.contentsOfDirectory(atPath: dir.path)) ?? [])
                .contains { $0.hasSuffix(".safetensors") }
            if !hasWeights { problems.append("no *.safetensors") }
            if !problems.isEmpty {
                out.append(BrokenStoreEntry(name: name, problems: problems))
            }
        }
        return out.sorted { $0.name < $1.name }
    }

    /// Delete a model directory (a direct child of the store root). Looks
    /// the entry up with `lstat` semantics (`.isSymbolicLinkKey`, which does
    /// not follow the link) rather than `fileExists`, which follows it — a
    /// `pull` symlink whose HF-cache target was pruned independently still
    /// sits in the store as a real filesystem entry and must be removable
    /// (#202), even though it reads as absent to a target-following check.
    public static func remove(root: URL, name: String) throws {
        guard isValidName(name) else {
            throw OpError.invalidName(name)
        }
        let dir = root.appendingPathComponent(
            name, isDirectory: true)
        var isDir: ObjCBool = false
        let existsFollowingLink = FileManager.default.fileExists(
            atPath: dir.path, isDirectory: &isDir)
        let isDanglingSymlink =
            !existsFollowingLink
            && ((try? dir.resourceValues(forKeys: [.isSymbolicLinkKey]))?
                .isSymbolicLink ?? false)
        guard (existsFollowingLink && isDir.boolValue) || isDanglingSymlink
        else { throw OpError.notFound(name) }
        do {
            try FileManager.default.removeItem(at: dir)
        } catch {
            throw OpError.io("remove failed: \(error)")
        }
    }

    /// Alias (symlink) or deep-copy `src` to a new bare `dst` name.
    /// Mirrors `athena cp`: default symlink (no multi-GB copy), or a
    /// real copy with `deepCopy`. Returns the destination URL.
    @discardableResult
    public static func copy(
        root: URL, src: String, dst: String,
        deepCopy: Bool, force: Bool
    ) throws -> URL {
        // C7: the destination was confined but the SOURCE was not — an
        // `src` of `/etc/passwd` or `../something` would be read and
        // copied/aliased out of the store. Confine both to bare child
        // names; a model is always a direct child of the store root (its
        // symlink may target the HF cache, but its store entry is a child).
        guard isValidName(src) else {
            throw OpError.invalidName(src)
        }
        let store = ModelStore(rootDirectory: root)
        // `src` was just validated non-empty above, so `resolve` always
        // returns a URL here — never the "no reference" nil case.
        guard let source = store.resolve(src) else {
            throw OpError.notFound(src)
        }
        let fm = FileManager.default
        guard fm.fileExists(atPath: source.path) else {
            throw OpError.notFound(src)
        }
        guard isValidName(dst) else {
            throw OpError.invalidName(dst)
        }
        let dest = root.appendingPathComponent(
            dst, isDirectory: true)
        if fm.fileExists(atPath: dest.path)
            || (try? dest.checkResourceIsReachable()) == true
        {
            guard force else { throw OpError.exists(dst) }
            try? fm.removeItem(at: dest)
        } else {
            // Clear a dangling symlink at the destination too.
            try? fm.removeItem(at: dest)
        }
        do {
            try fm.createDirectory(
                at: root, withIntermediateDirectories: true)
            if deepCopy {
                try fm.copyItem(
                    at: source.resolvingSymlinksInPath(), to: dest)
            } else {
                try fm.createSymbolicLink(
                    at: dest, withDestinationURL: source)
            }
        } catch {
            throw OpError.io("cp failed: \(error)")
        }
        return dest
    }

    // MARK: Prune (shared by `athena prune` + queued model_prune)

    public struct Victim: Sendable {
        public let name: String
        public let problems: [String]
    }
    public struct PruneResult: Sendable {
        public let victims: [Victim]
        public let removed: Int
        public let failed: Int
        public let dryRun: Bool
    }

    /// Only prune things that are plausibly a model: a symlink (how
    /// `pull` lands) or a dir holding model-shaped files. An unrelated
    /// dir is left strictly alone.
    private static func looksLikeModel(_ url: URL, isSymlink: Bool)
        -> Bool
    {
        if isSymlink { return true }
        let fm = FileManager.default
        if fm.fileExists(
            atPath: url.appendingPathComponent("config.json").path)
        {
            return true
        }
        let kids =
            (try? fm.contentsOfDirectory(atPath: url.path)) ?? []
        return kids.contains {
            $0.hasSuffix(".safetensors") || $0.hasPrefix("tokenizer")
        }
    }

    /// Scan the store for broken/dangling models (dead `pull` symlink,
    /// half-converted dir, missing config/safetensors). With
    /// `dryRun:false`, removes them. Throws `OpError.io` if the store
    /// dir is absent.
    public static func prune(root: URL, dryRun: Bool) throws
        -> PruneResult
    {
        let fm = FileManager.default
        guard
            let entries = try? fm.contentsOfDirectory(
                at: root,
                includingPropertiesForKeys: [.isSymbolicLinkKey])
        else { throw OpError.io("no store at \(root.path)") }

        var victims: [Victim] = []
        for e in entries.sorted(by: { $0.path < $1.path }) {
            let isSymlink =
                (try? e.resourceValues(forKeys: [.isSymbolicLinkKey])
                    .isSymbolicLink) ?? false
            guard looksLikeModel(e, isSymlink: isSymlink) else {
                continue
            }
            let problems = ModelHealth.check(e, loaderRules: false)
            if !problems.isEmpty {
                victims.append(
                    Victim(
                        name: e.lastPathComponent,
                        problems: problems))
            }
        }
        if dryRun || victims.isEmpty {
            return PruneResult(
                victims: victims, removed: 0, failed: 0,
                dryRun: dryRun)
        }
        var removed = 0, failed = 0
        for v in victims {
            // C24: victims come from `contentsOfDirectory` (bare names),
            // but assert the child invariant before a removeItem so the
            // delete can never reach outside the store root.
            guard isValidName(v.name) else {
                failed += 1
                continue
            }
            do {
                try fm.removeItem(
                    at: root.appendingPathComponent(v.name))
                removed += 1
            } catch {
                failed += 1
            }
        }
        return PruneResult(
            victims: victims, removed: removed, failed: failed,
            dryRun: false)
    }
}
