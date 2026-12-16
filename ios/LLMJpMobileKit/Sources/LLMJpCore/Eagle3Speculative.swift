import Foundation

#if canImport(MLX) && canImport(MLXLMCommon)
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Configurations

struct EagleLlamaConfig: Codable, Sendable {
    let hiddenSize: Int
    let numHiddenLayers: Int
    let intermediateSize: Int
    let numAttentionHeads: Int
    let numKeyValueHeads: Int
    let headDim: Int?
    let rmsNormEps: Float
    let vocabSize: Int
    let ropeTheta: Float?
    let tieWordEmbeddings: Bool?

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case numHiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case rmsNormEps = "rms_norm_eps"
        case vocabSize = "vocab_size"
        case ropeTheta = "rope_theta"
        case tieWordEmbeddings = "tie_word_embeddings"
    }

    var resolvedHeadDim: Int {
        headDim ?? (hiddenSize / numAttentionHeads)
    }

    var resolvedRopeTheta: Float {
        ropeTheta ?? 500_000.0
    }
}

struct Eagle3QuantConfig: Codable, Sendable {
    let bits: Int
    let groupSize: Int
    let mode: String
    let lmHeadBits: Int?
    let lmHeadGroupSize: Int?

    enum CodingKeys: String, CodingKey {
        case bits
        case groupSize = "group_size"
        case mode
        case lmHeadBits = "lm_head_bits"
        case lmHeadGroupSize = "lm_head_group_size"
    }
}

struct Eagle3BundleConfig: Codable, Sendable {
    let hiddenSize: Int
    let intermediateSize: Int
    let numAttentionHeads: Int
    let numKeyValueHeads: Int
    let headDim: Int
    let rmsNormEps: Float
    let ropeTheta: Float
    let draftVocabSize: Int
    let targetVocabSize: Int
    let auxAfterLayers: [Int]
    let recommendedK: Int
    let quantization: Eagle3QuantConfig?

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case draftVocabSize = "draft_vocab_size"
        case targetVocabSize = "target_vocab_size"
        case auxAfterLayers = "aux_after_layers"
        case recommendedK = "recommended_k"
        case quantization
    }
}

private struct FusedQuantizedLinearBox {
    var layer: QuantizedLinear?
}

private func makeFusedQuantizedLinear(_ linears: [Linear]) -> QuantizedLinear? {
    var qLinears: [QuantizedLinear] = []
    qLinears.reserveCapacity(linears.count)
    for l in linears {
        guard let ql = l as? QuantizedLinear, ql.bias == nil, ql.globalScale == nil else {
            return nil
        }
        qLinears.append(ql)
    }
    guard let first = qLinears.first else { return nil }
    for ql in qLinears.dropFirst() {
        guard ql.bits == first.bits,
              ql.groupSize == first.groupSize,
              ql.mode == first.mode,
              (ql.biases == nil) == (first.biases == nil)
        else { return nil }
    }
    let w = concatenated(qLinears.map { $0.weight }, axis: 0)
    let s = concatenated(qLinears.map { $0.scales }, axis: 0)
    let b: MLXArray? = first.biases != nil
        ? concatenated(qLinears.compactMap { $0.biases }, axis: 0)
        : nil
    if let b {
        eval(w, s, b)
    } else {
        eval(w, s)
    }
    return QuantizedLinear(
        weight: w,
        bias: nil,
        scales: s,
        biases: b,
        groupSize: first.groupSize,
        bits: first.bits,
        mode: first.mode
    )
}

@inline(__always)
private func applyRoPE(_ x: MLXArray, rope: RoPE, offset: Int, positions: MLXArray?) -> MLXArray {
    guard let positions else {
        return rope(x, offset: offset)
    }
    // x: [1, nHeads, M, headDim], positions: [M] Int32 -> [M, nHeads, 1, headDim]
    let batched = x.squeezed(axis: 0).transposed(1, 0, 2).expandedDimensions(axis: 2)
    let rotated = rope(batched, offset: positions)
    return rotated.squeezed(axis: 2).transposed(1, 0, 2).expandedDimensions(axis: 0)
}

/// FP16 KV cache supporting O(1) in-place compaction of accepted EAGLE-3 tree verification paths.
final class EagleTreeKVCache: BaseKVCache {
    private var keys: MLXArray?
    private var values: MLXArray?
    #if os(macOS)
    let step = MacTuning.current.kvCacheStep
    #else
    let step = 256
    #endif

    override var isTrimmable: Bool { true }

    override func innerState() -> [MLXArray] {
        [keys, values].compactMap { $0 }
    }

    override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        let previous = self.offset
        let reset: Bool
        if let currentKeys = self.keys, (previous + keys.dim(2)) > currentKeys.dim(2) {
            reset = true
        } else {
            reset = (self.keys == nil)
        }
        if reset {
            let B = keys.dim(0)
            let kvHeads = keys.dim(1)
            let kHeadDim = keys.dim(3)
            let vHeadDim = values.dim(3)
            let nSteps = (step + keys.dim(2) - 1) / step
            let newK = MLXArray.zeros([B, kvHeads, nSteps * step, kHeadDim], dtype: keys.dtype)
            let newV = MLXArray.zeros([B, kvHeads, nSteps * step, vHeadDim], dtype: values.dtype)
            if var curK = self.keys, var curV = self.values {
                if previous % step != 0 {
                    curK = curK[.ellipsis, ..<previous, 0...]
                    curV = curV[.ellipsis, ..<previous, 0...]
                }
                self.keys = concatenated([curK, newK], axis: 2)
                self.values = concatenated([curV, newV], axis: 2)
            } else {
                self.keys = newK
                self.values = newV
            }
        }
        self.offset += keys.dim(2)
        self.keys?[.ellipsis, previous ..< self.offset, 0...] = keys
        self.values?[.ellipsis, previous ..< self.offset, 0...] = values
        return (
            self.keys![.ellipsis, ..<self.offset, 0...],
            self.values![.ellipsis, ..<self.offset, 0...]
        )
    }

    @discardableResult
    override func trim(_ n: Int) -> Int {
        let trimmed = Swift.min(self.offset, n)
        self.offset -= trimmed
        return trimmed
    }

    func quantizedPrefix(_ count: Int) -> QuantizedKVCache? {
        guard count > 0, count <= offset, let keys, let values else { return nil }
        let cache = QuantizedKVCache(groupSize: 64, bits: 8)
        _ = cache.updateQuantized(keys: keys[.ellipsis, ..<count, 0...],
                                  values: values[.ellipsis, ..<count, 0...])
        return cache
    }

    /// Compacts accepted tree node slots `baseOffset + relativeIndices[i]` into `baseOffset ..< baseOffset + count` in place.
    func compactTree(baseOffset: Int, relativeIndices: [Int]) {
        let count = relativeIndices.count
        var isContiguousPrefix = true
        for (i, rel) in relativeIndices.enumerated() {
            if i != rel {
                isContiguousPrefix = false
                break
            }
        }
        if isContiguousPrefix {
            self.offset = baseOffset + count
            return
        }
        guard var kBuf = self.keys, var vBuf = self.values else {
            self.offset = baseOffset + count
            return
        }
        let absIdx = MLXArray(relativeIndices.map { Int32(baseOffset + $0) })
        let gatheredK = take(kBuf, absIdx, axis: 2)
        let gatheredV = take(vBuf, absIdx, axis: 2)
        kBuf[.ellipsis, baseOffset ..< (baseOffset + count), 0...] = gatheredK
        vBuf[.ellipsis, baseOffset ..< (baseOffset + count), 0...] = gatheredV
        self.keys = kBuf
        self.values = vBuf
        self.offset = baseOffset + count
    }
}

/// Static specification of an EAGLE-3 verification tree of `M` nodes (node 0 = root `lastAcceptedToken`).
struct EagleTreeSpec: @unchecked Sendable {
    struct DraftLevelPlan: @unchecked Sendable {
        /// Indices into the full tree (`1..<M`) of nodes being fed into `draft.stepTree` at this level.
        let inputTreeNodes: [Int]
        /// For each input node, which index in the PREVIOUS draft level output (`0..<prevOutCount`) supplies its hidden state (`-1` means root `lastDraftH`).
        let hiddenSourceIdx: [Int]
        /// For each input node, how many Top-B children to expand from its draft logits.
        let fanoutPerInput: [Int]
        /// Ancestor mask `[L, prevDraftAdded + L]` over the nodes added to `draftCache` during this tree build.
        let draftLocalMask: MLXArray
        /// Relative depth offset (`0` for depth-1 inputs, `1` for depth-2 inputs, ...).
        let relativeDepth: Int
    }

    let name: String
    let parents: [Int]       // length M; parents[0] == -1
    let depths: [Int]        // length M; depths[0] == 0
    let children: [[Int]]    // children[u] = child node indices in descending rank order
    let rootFanout: Int      // number of depth-1 children of root (node 0)
    let maxDepth: Int
    let draftLevels: [DraftLevelPlan]
    let targetLocalMask: MLXArray // [M, M] Bool
    let depthsArray: MLXArray     // [M] Int32

    var nodeCount: Int { parents.count }

    /// Builds a tree spec from `parents` (must be level-ordered by depth, parents[0] == -1).
    init(name: String, parents: [Int]) {
        self.name = name
        self.parents = parents
        let M = parents.count
        var depths = Array(repeating: 0, count: M)
        var children = Array(repeating: [Int](), count: M)
        for i in 1..<M {
            let p = parents[i]
            precondition(p >= 0 && p < i, "Tree parents must be topologically ordered")
            depths[i] = depths[p] + 1
            children[p].append(i)
        }
        self.depths = depths
        self.children = children
        self.rootFanout = children[0].count
        self.depthsArray = MLXArray(depths.map { Int32($0) })

        // Precompute [M, M] Bool ancestor mask for target verification
        var maskFlat = Array(repeating: false, count: M * M)
        for i in 0..<M {
            var cur = i
            while cur >= 0 {
                maskFlat[i * M + cur] = true
                cur = parents[cur]
            }
        }
        self.targetLocalMask = MLXArray(maskFlat).reshaped([M, M])

        // Build level-by-level draft execution plans (only for nodes that have children!)
        let maxDepth = depths.max() ?? 0
        self.maxDepth = maxDepth
        var plans: [DraftLevelPlan] = []
        var draftSlotOfTreeNode = Array(repeating: -1, count: M)
        var draftAddedCount = 0
        var prevLevelOutputSlot = Array(repeating: -1, count: M)

        if maxDepth >= 2 {
            for d in 1..<maxDepth {
                let inputs = (1..<M).filter { depths[$0] == d && !children[$0].isEmpty }
                if inputs.isEmpty { break }
                let L = inputs.count
                let hiddenSrc = inputs.map { node -> Int in
                    let p = parents[node]
                    return p == 0 ? -1 : prevLevelOutputSlot[p]
                }
                let fanouts = inputs.map { children[$0].count }
                for (localIdx, node) in inputs.enumerated() {
                    draftSlotOfTreeNode[node] = draftAddedCount + localIdx
                }
                let cols = draftAddedCount + L
                var dMask = Array(repeating: false, count: L * cols)
                for (row, node) in inputs.enumerated() {
                    var cur = node
                    while cur > 0 {
                        let slot = draftSlotOfTreeNode[cur]
                        if slot >= 0 {
                            dMask[row * cols + slot] = true
                        }
                        cur = parents[cur]
                    }
                }
                let maskArr = MLXArray(dMask).reshaped([L, cols])
                plans.append(DraftLevelPlan(
                    inputTreeNodes: inputs,
                    hiddenSourceIdx: hiddenSrc,
                    fanoutPerInput: fanouts,
                    draftLocalMask: maskArr,
                    relativeDepth: d - 1
                ))
                for (localIdx, node) in inputs.enumerated() {
                    prevLevelOutputSlot[node] = localIdx
                }
                draftAddedCount += L
            }
        }
        self.draftLevels = plans
    }

    /// M=8, depth 3: 1 + 2 + 3 + 2 = 8 nodes (2 draft passes)
    static let t8_232 = EagleTreeSpec(
        name: "T8_232",
        parents: [-1, 0, 0, 1, 1, 2, 3, 5]
    )

    /// M=8, depth 3: 1 + 3 + 3 + 1 = 8 nodes (2 draft passes; widest at depth 1)
    static let t8_331 = EagleTreeSpec(
        name: "T8_331",
        parents: [-1, 0, 0, 0, 1, 1, 2, 4]
    )

    /// M=8, depth 4: 1 + 2 + 2 + 2 + 1 = 8 nodes (3 draft passes; deeper main path)
    static let t8_2221 = EagleTreeSpec(
        name: "T8_2221",
        parents: [-1, 0, 0, 1, 2, 3, 4, 5]
    )

    /// M=8, depth 4: 1 + 3 + 2 + 1 + 1 = 8 nodes (3 draft passes; Top-3 at depth 1 + depth-4 main path)
    static let t8_3211 = EagleTreeSpec(
        name: "T8_3211",
        parents: [-1, 0, 0, 0, 1, 2, 4, 6]
    )

    /// M=16, depth 5: 1 + 3 + 5 + 4 + 2 + 1 = 16 nodes (4 draft passes; wide + deep)
    static let t16 = EagleTreeSpec(
        name: "T16",
        parents: [-1, 0, 0, 0, 1, 1, 2, 2, 3, 4, 4, 5, 6, 9, 10, 13]
    )
}

// MARK: - Llama Target Model with Intermediate Aux Hidden States (for EAGLE-3)

final class EagleLlamaAttention: Module {
    let nHeads: Int
    let nKVHeads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var wq: Linear
    @ModuleInfo(key: "k_proj") var wk: Linear
    @ModuleInfo(key: "v_proj") var wv: Linear
    @ModuleInfo(key: "o_proj") var wo: Linear
    let rope: RoPE
    private var fusedQKV = FusedQuantizedLinearBox()

    init(_ cfg: EagleLlamaConfig) {
        self.nHeads = cfg.numAttentionHeads
        self.nKVHeads = cfg.numKeyValueHeads
        self.headDim = cfg.resolvedHeadDim
        self.scale = pow(Float(headDim), -0.5)

        let dim = cfg.hiddenSize
        self._wq.wrappedValue = Linear(dim, nHeads * headDim, bias: false)
        self._wk.wrappedValue = Linear(dim, nKVHeads * headDim, bias: false)
        self._wv.wrappedValue = Linear(dim, nKVHeads * headDim, bias: false)
        self._wo.wrappedValue = Linear(nHeads * headDim, dim, bias: false)
        self.rope = RoPE(dimensions: headDim, traditional: false, base: cfg.resolvedRopeTheta)
    }

    func fuseQKVIfQuantized() {
        guard let fused = makeFusedQuantizedLinear([wq, wk, wv]) else { return }
        fusedQKV.layer = fused
        let tiny = Linear(weight: MLXArray.zeros([1, 1], dtype: .float16))
        self.update(modules: ModuleChildren.unflattened([
            "q_proj": tiny,
            "k_proj": tiny,
            "v_proj": tiny,
        ]))
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        positions: MLXArray? = nil
    ) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))
        var q: MLXArray
        var k: MLXArray
        let v: MLXArray
        if let qkv = fusedQKV.layer {
            let proj = qkv(x)
            let qDim = nHeads * headDim
            let kvDim = nKVHeads * headDim
            let parts = split(proj, indices: [qDim, qDim + kvDim], axis: -1)
            q = parts[0].reshaped(B, L, nHeads, headDim).transposed(0, 2, 1, 3)
            k = parts[1].reshaped(B, L, nKVHeads, headDim).transposed(0, 2, 1, 3)
            v = parts[2].reshaped(B, L, nKVHeads, headDim).transposed(0, 2, 1, 3)
        } else {
            q = wq(x).reshaped(B, L, nHeads, headDim).transposed(0, 2, 1, 3)
            k = wk(x).reshaped(B, L, nKVHeads, headDim).transposed(0, 2, 1, 3)
            v = wv(x).reshaped(B, L, nKVHeads, headDim).transposed(0, 2, 1, 3)
        }

        let offset = cache?.offset ?? 0
        q = applyRoPE(q, rope: rope, offset: offset, positions: positions)
        k = applyRoPE(k, rope: rope, offset: offset, positions: positions)

        let out = eagleAttentionWithCacheUpdate(
            queries: q,
            keys: k,
            values: v,
            cache: cache,
            scale: scale,
            mask: mask
        )
        .transposed(0, 2, 1, 3)
        .reshaped(B, L, -1)

        return wo(out)
    }
}

final class EagleLlamaMLP: Module {
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "up_proj") var up: Linear
    @ModuleInfo(key: "down_proj") var down: Linear
    private var fusedGateUp = FusedQuantizedLinearBox()

    init(hiddenSize: Int, intermediateSize: Int) {
        self._gate.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._up.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._down.wrappedValue = Linear(intermediateSize, hiddenSize, bias: false)
    }

    func fuseGateUpIfQuantized() {
        guard let fused = makeFusedQuantizedLinear([gate, up]) else { return }
        fusedGateUp.layer = fused
        let tiny = Linear(weight: MLXArray.zeros([1, 1], dtype: .float16))
        self.update(modules: ModuleChildren.unflattened([
            "gate_proj": tiny,
            "up_proj": tiny,
        ]))
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        if let gateUp = fusedGateUp.layer {
            let parts = split(gateUp(x), parts: 2, axis: -1)
            return down(silu(parts[0]) * parts[1])
        }
        return down(silu(gate(x)) * up(x))
    }
}

final class EagleLlamaBlock: Module {
    @ModuleInfo(key: "self_attn") var attention: EagleLlamaAttention
    @ModuleInfo(key: "mlp") var mlp: EagleLlamaMLP
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    init(_ cfg: EagleLlamaConfig) {
        self._attention.wrappedValue = EagleLlamaAttention(cfg)
        self._mlp.wrappedValue = EagleLlamaMLP(
            hiddenSize: cfg.hiddenSize,
            intermediateSize: cfg.intermediateSize
        )
        self._inputLayerNorm.wrappedValue = RMSNorm(
            dimensions: cfg.hiddenSize,
            eps: cfg.rmsNormEps
        )
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(
            dimensions: cfg.hiddenSize,
            eps: cfg.rmsNormEps
        )
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        positions: MLXArray? = nil
    ) -> MLXArray {
        let h = x + attention(inputLayerNorm(x), mask: mask, cache: cache, positions: positions)
        return h + mlp(postAttentionLayerNorm(h))
    }
}

final class EagleLlamaInner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    let layers: [EagleLlamaBlock]
    let norm: RMSNorm

    init(_ cfg: EagleLlamaConfig) {
        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: cfg.vocabSize,
            dimensions: cfg.hiddenSize
        )
        self.layers = (0..<cfg.numHiddenLayers).map { _ in EagleLlamaBlock(cfg) }
        self.norm = RMSNorm(dimensions: cfg.hiddenSize, eps: cfg.rmsNormEps)
    }
}

final class EagleLlamaTargetModel: Module {
    let config: EagleLlamaConfig
    @ModuleInfo(key: "model") var model: EagleLlamaInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    init(_ cfg: EagleLlamaConfig) {
        self.config = cfg
        self._model.wrappedValue = EagleLlamaInner(cfg)
        if !(cfg.tieWordEmbeddings ?? false) {
            self._lmHead.wrappedValue = Linear(cfg.hiddenSize, cfg.vocabSize, bias: false)
        }
    }

    func makeCaches(kvBits: Int?) -> [KVCache] {
        if let bits = kvBits {
            return (0..<config.numHiddenLayers).map { _ in QuantizedKVCache(groupSize: 64, bits: bits) }
        } else {
            return (0..<config.numHiddenLayers).map { _ in EagleTreeKVCache() }
        }
    }

    func embed(_ inputs: MLXArray) -> MLXArray {
        model.embedTokens(inputs)
    }

    func forward(_ inputs: MLXArray, cache: [KVCache], lastOnly: Bool = false) -> MLXArray {
        var h = model.embedTokens(inputs)
        let mask = createAttentionMask(h: h, cache: cache.first)
        for (i, layer) in model.layers.enumerated() {
            h = layer(h, mask: mask, cache: cache[i])
        }
        let hOut = lastOnly ? h[0..., (h.dim(1) - 1)..., 0...] : h
        let normed = model.norm(hOut)
        if let lmHead {
            return lmHead(normed)
        }
        return model.embedTokens.asLinear(normed)
    }

    func forwardWithAux(
        _ inputs: MLXArray,
        cache: [KVCache],
        auxAfterLayers: Set<Int>,
        lastOnly: Bool = false,
        customMask: MLXFast.ScaledDotProductAttentionMaskMode? = nil,
        positions: MLXArray? = nil
    ) -> (logits: MLXArray, auxConcat: MLXArray) {
        var h = model.embedTokens(inputs)
        let mask = customMask ?? createAttentionMask(h: h, cache: cache.first)
        var auxList: [MLXArray] = []
        auxList.reserveCapacity(auxAfterLayers.count)
        for (i, layer) in model.layers.enumerated() {
            h = layer(h, mask: mask, cache: cache[i], positions: positions)
            if auxAfterLayers.contains(i) {
                auxList.append(h)
            }
        }
        let auxConcat = concatenated(auxList, axis: -1)
        let hOut = lastOnly ? h[0..., (h.dim(1) - 1)..., 0...] : h
        let normed = model.norm(hOut)
        let logits = lmHead != nil ? lmHead!(normed) : model.embedTokens.asLinear(normed)
        return (logits, auxConcat)
    }

    /// Forward pass capturing only intermediate aux hidden states (skips final RMSNorm & lm_head; used for chunked prefill & prewarm).
    func forwardAuxOnly(
        _ inputs: MLXArray,
        cache: [KVCache],
        auxAfterLayers: Set<Int>
    ) -> MLXArray {
        var h = model.embedTokens(inputs)
        let mask = createAttentionMask(h: h, cache: cache.first)
        var auxList: [MLXArray] = []
        auxList.reserveCapacity(auxAfterLayers.count)
        for (i, layer) in model.layers.enumerated() {
            h = layer(h, mask: mask, cache: cache[i])
            if auxAfterLayers.contains(i) {
                auxList.append(h)
            }
        }
        return concatenated(auxList, axis: -1)
    }

    /// Loads top-level `*.safetensors` only (avoiding recursive pickup of `eagle3/weights.safetensors`).
    func loadTopLevelWeights(
        modelDirectory: URL,
        perLayerQuantization: BaseConfiguration.PerLayerQuantization?
    ) throws {
        // Scope `weights` and `params` strictly to parameter loading so ARC releases all unfused
        // Q/K/V and Gate/Up tensors immediately as each layer is fused (avoids a ~2.3 GB peak RAM spike
        // that can trigger iOS Jetsam on 12 GB devices).
        try autoreleasepool {
            let entries = try FileManager.default.contentsOfDirectory(
                at: modelDirectory,
                includingPropertiesForKeys: nil,
                options: [.skipsHiddenFiles]
            )
            var weights: [String: MLXArray] = [:]
            for url in entries where url.pathExtension == "safetensors" {
                let loaded = try loadArrays(url: url)
                for (k, v) in loaded where !k.contains("self_attn.rotary_emb.inv_freq") {
                    weights[k] = v
                }
            }

            if let perLayerQuantization {
                quantize(model: self) { path, _ in
                    guard weights["\(path).scales"] != nil else { return nil }
                    return perLayerQuantization.quantization(layer: path)?.asTuple
                }
            }

            let params = ModuleParameters.unflattened(weights)
            weights.removeAll(keepingCapacity: false)
            try update(parameters: params, verify: [.all])
            eval(self)
        }
        Memory.clearCache()

        let disableFusion = ProcessInfo.processInfo.environment["LLMJP_DISABLE_FUSION"] == "1"
        if !disableFusion {
            for layer in model.layers {
                autoreleasepool {
                    layer.attention.fuseQKVIfQuantized()
                    layer.mlp.fuseGateUpIfQuantized()
                }
                Memory.clearCache()
            }
        }
    }
}

// MARK: - 1-Layer EAGLE-3 Draft Model (~260 MB at 4-bit)

final class Eagle3Attention: Module {
    let nHeads: Int
    let nKVHeads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var wq: Linear
    @ModuleInfo(key: "k_proj") var wk: Linear
    @ModuleInfo(key: "v_proj") var wv: Linear
    @ModuleInfo(key: "o_proj") var wo: Linear
    let rope: RoPE
    private var fusedQKV = FusedQuantizedLinearBox()

    init(_ cfg: Eagle3BundleConfig) {
        self.nHeads = cfg.numAttentionHeads
        self.nKVHeads = cfg.numKeyValueHeads
        self.headDim = cfg.headDim
        self.scale = pow(Float(headDim), -0.5)

        let inDim = cfg.hiddenSize * 2
        self._wq.wrappedValue = Linear(inDim, nHeads * headDim, bias: false)
        self._wk.wrappedValue = Linear(inDim, nKVHeads * headDim, bias: false)
        self._wv.wrappedValue = Linear(inDim, nKVHeads * headDim, bias: false)
        self._wo.wrappedValue = Linear(nHeads * headDim, cfg.hiddenSize, bias: false)
        self.rope = RoPE(dimensions: headDim, traditional: false, base: cfg.ropeTheta)
    }

    func fuseQKVIfQuantized() {
        guard let fused = makeFusedQuantizedLinear([wq, wk, wv]) else { return }
        fusedQKV.layer = fused
        let tiny = Linear(weight: MLXArray.zeros([1, 1], dtype: .float16))
        self.update(modules: ModuleChildren.unflattened([
            "q_proj": tiny,
            "k_proj": tiny,
            "v_proj": tiny,
        ]))
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache,
        positions: MLXArray? = nil
    ) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))
        var q: MLXArray
        var k: MLXArray
        let v: MLXArray
        if let qkv = fusedQKV.layer {
            let proj = qkv(x)
            let qDim = nHeads * headDim
            let kvDim = nKVHeads * headDim
            let parts = split(proj, indices: [qDim, qDim + kvDim], axis: -1)
            q = parts[0].reshaped(B, L, nHeads, headDim).transposed(0, 2, 1, 3)
            k = parts[1].reshaped(B, L, nKVHeads, headDim).transposed(0, 2, 1, 3)
            v = parts[2].reshaped(B, L, nKVHeads, headDim).transposed(0, 2, 1, 3)
        } else {
            q = wq(x).reshaped(B, L, nHeads, headDim).transposed(0, 2, 1, 3)
            k = wk(x).reshaped(B, L, nKVHeads, headDim).transposed(0, 2, 1, 3)
            v = wv(x).reshaped(B, L, nKVHeads, headDim).transposed(0, 2, 1, 3)
        }

        let offset = cache.offset
        q = applyRoPE(q, rope: rope, offset: offset, positions: positions)
        k = applyRoPE(k, rope: rope, offset: offset, positions: positions)

        let out = eagleAttentionWithCacheUpdate(
            queries: q,
            keys: k,
            values: v,
            cache: cache,
            scale: scale,
            mask: mask
        )
        .transposed(0, 2, 1, 3)
        .reshaped(B, L, -1)

        return wo(out)
    }
}

final class Eagle3MidLayer: Module {
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "hidden_norm") var hiddenNorm: RMSNorm
    @ModuleInfo(key: "self_attn") var attention: Eagle3Attention
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm
    @ModuleInfo(key: "mlp") var mlp: EagleLlamaMLP

    init(_ cfg: Eagle3BundleConfig) {
        self._inputLayerNorm.wrappedValue = RMSNorm(dimensions: cfg.hiddenSize, eps: cfg.rmsNormEps)
        self._hiddenNorm.wrappedValue = RMSNorm(dimensions: cfg.hiddenSize, eps: cfg.rmsNormEps)
        self._attention.wrappedValue = Eagle3Attention(cfg)
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: cfg.hiddenSize, eps: cfg.rmsNormEps)
        self._mlp.wrappedValue = EagleLlamaMLP(
            hiddenSize: cfg.hiddenSize,
            intermediateSize: cfg.intermediateSize
        )
    }

    func callAsFunction(
        inputsEmbeds: MLXArray,
        hiddenStates: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache,
        positions: MLXArray? = nil
    ) -> MLXArray {
        let residual = hiddenStates
        let e = inputLayerNorm(inputsEmbeds)
        let h = hiddenNorm(hiddenStates)
        let concatIn = concatenated([e, h], axis: -1)
        let afterAttn = residual + attention(concatIn, mask: mask, cache: cache, positions: positions)
        return afterAttn + mlp(postAttentionLayerNorm(afterAttn))
    }
}

final class Eagle3DraftModel: Module {
    private struct VocabTable {
        let gpu: MLXArray
    }

    let config: Eagle3BundleConfig
    let draftToTarget: [UInt32]
    private let vocabTable: VocabTable
    var draftToTargetGPU: MLXArray { vocabTable.gpu }
    let auxLayerSet: Set<Int>

    @ModuleInfo(key: "fc") var fc: Linear
    @ModuleInfo(key: "midlayer") var midlayer: Eagle3MidLayer
    @ModuleInfo(key: "norm") var norm: RMSNorm
    @ModuleInfo(key: "lm_head") var lmHead: Linear

    init(bundleDirectory: URL) throws {
        let cfgURL = bundleDirectory.appendingPathComponent("eagle3_config.json")
        let cfgData = try Data(contentsOf: cfgURL)
        let cfg = try JSONDecoder().decode(Eagle3BundleConfig.self, from: cfgData)
        self.config = cfg
        self.auxLayerSet = Set(cfg.auxAfterLayers)

        self._fc.wrappedValue = Linear(cfg.hiddenSize * 3, cfg.hiddenSize, bias: false)
        self._midlayer.wrappedValue = Eagle3MidLayer(cfg)
        self._norm.wrappedValue = RMSNorm(dimensions: cfg.hiddenSize, eps: cfg.rmsNormEps)
        self._lmHead.wrappedValue = Linear(cfg.hiddenSize, cfg.draftVocabSize, bias: false)

        let weightsURL = bundleDirectory.appendingPathComponent("weights.safetensors")
        var weights = try loadArrays(url: weightsURL)
        guard let d2tArr = weights.removeValue(forKey: "draft_to_target") else {
            throw NSError(domain: "Eagle3DraftModel", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "Missing draft_to_target table in eagle3/weights.safetensors",
            ])
        }
        let d2tInt32 = d2tArr.asType(.int32)
        eval(d2tInt32)
        self.vocabTable = VocabTable(gpu: d2tInt32)
        self.draftToTarget = d2tInt32.asArray(Int32.self).map { UInt32($0) }

        super.init()

        try autoreleasepool {
            if let q = cfg.quantization {
                quantize(model: self) { path, _ in
                    guard weights["\(path).scales"] != nil else { return nil }
                    if path == "lm_head", let lhBits = q.lmHeadBits {
                        return (groupSize: q.lmHeadGroupSize ?? q.groupSize, bits: lhBits, mode: .affine)
                    }
                    return (groupSize: q.groupSize, bits: q.bits, mode: .affine)
                }
            }
            let params = ModuleParameters.unflattened(weights)
            weights.removeAll(keepingCapacity: false)
            try update(parameters: params, verify: [.all])
            eval(self)
        }
        Memory.clearCache()

        let disableFusion = ProcessInfo.processInfo.environment["LLMJP_DISABLE_FUSION"] == "1"
        if !disableFusion {
            autoreleasepool {
                midlayer.attention.fuseQKVIfQuantized()
                midlayer.mlp.fuseGateUpIfQuantized()
            }
            Memory.clearCache()
        }
    }

    func projectAux(_ auxConcat: MLXArray) -> MLXArray {
        fc(auxConcat)
    }

    func step(
        inputsEmbeds: MLXArray,
        hiddenStates: MLXArray,
        cache: KVCache,
        lastOnly: Bool = false,
        customMask: MLXFast.ScaledDotProductAttentionMaskMode? = nil,
        positions: MLXArray? = nil
    ) -> (hidden: MLXArray, logits: MLXArray) {
        let mask = customMask ?? createAttentionMask(h: hiddenStates, cache: cache)
        let h = midlayer(
            inputsEmbeds: inputsEmbeds,
            hiddenStates: hiddenStates,
            mask: mask,
            cache: cache,
            positions: positions
        )
        let hOut = lastOnly ? h[0..., (h.dim(1) - 1)..., 0...] : h
        let logits = lmHead(norm(hOut))
        return (hOut, logits)
    }

    /// Advances draft KV cache without computing `lm_head` logits (used for intermediate chunks & prewarm).
    func stepNoLogits(
        inputsEmbeds: MLXArray,
        hiddenStates: MLXArray,
        cache: KVCache
    ) {
        let mask = createAttentionMask(h: hiddenStates, cache: cache)
        _ = midlayer(inputsEmbeds: inputsEmbeds, hiddenStates: hiddenStates, mask: mask, cache: cache)
    }
}

// MARK: - Fixed Quantized SDPA (works around mlx-swift-lm 2.31.3 Float.leastNormalMagnitude causal mask bug)

/// Routes to `MLXFast.scaledDotProductAttention` for FP16 caches or a fixed quantized SDPA
/// for `QuantizedKVCache` (upstream `mlx-swift-lm` 2.31.3 mistakenly masks causal positions
/// with `+Float.leastNormalMagnitude` instead of `-Float.infinity`, corrupting prefill & EAGLE-3).
func eagleAttentionWithCacheUpdate(
    queries: MLXArray,
    keys: MLXArray,
    values: MLXArray,
    cache: KVCache?,
    scale: Float,
    mask: MLXFast.ScaledDotProductAttentionMaskMode
) -> MLXArray {
    guard let cache else {
        return MLXFast.scaledDotProductAttention(
            queries: queries, keys: keys, values: values, scale: scale, mask: mask
        )
    }
    if let qCache = cache as? QuantizedKVCacheProtocol {
        let (quantizedKeys, quantizedValues) = qCache.updateQuantized(keys: keys, values: values)
        let (B, nQHeads, L, D) = (queries.dim(0), queries.dim(1), queries.dim(2), queries.dim(3))
        let nKVHeads = quantizedKeys.0.dim(-3)
        let nRepeats = nQHeads / nKVHeads

        var scaledQ = queries * scale
        var qK = quantizedKeys
        var qV = quantizedValues
        if nRepeats > 1 {
            scaledQ = scaledQ.reshaped([B, nKVHeads, nRepeats, L, D])
            qK = (
                expandedDimensions(qK.0, axis: -3),
                expandedDimensions(qK.1, axis: -3),
                qK.2.map { expandedDimensions($0, axis: -3) }
            )
            qV = (
                expandedDimensions(qV.0, axis: -3),
                expandedDimensions(qV.1, axis: -3),
                qV.2.map { expandedDimensions($0, axis: -3) }
            )
        }

        var scores = quantizedMM(
            scaledQ, qK.0, scales: qK.1, biases: qK.2,
            transpose: true, groupSize: qCache.groupSize, bits: qCache.bits, mode: qCache.mode
        )
        let negInf = MLXArray(-Float.infinity).asType(scores.dtype)
        switch mask {
        case .causal:
            let (qL, kL) = (scores.dim(-2), scores.dim(-1))
            let qIdx = MLXArray(0..<qL) + MLXArray(kL - qL)
            let kIdx = MLXArray(0..<kL)
            let causalMask = greaterEqual(
                expandedDimensions(qIdx, axis: -1),
                expandedDimensions(kIdx, axis: -2)
            )
            scores = MLX.where(causalMask, scores, negInf)
        case .array(let maskArray):
            if maskArray.dtype == .bool {
                scores = MLX.where(maskArray, scores, negInf)
            } else {
                scores = scores + maskArray
            }
        case .arrays(let maskArrays):
            if let maskArray = maskArrays.first {
                if maskArray.dtype == .bool {
                    scores = MLX.where(maskArray, scores, negInf)
                } else {
                    scores = scores + maskArray
                }
            }
        case .none:
            break
        }

        let attnWeights = softmax(scores, axis: -1, precise: true)
        var out = quantizedMM(
            attnWeights, qV.0, scales: qV.1, biases: qV.2,
            transpose: false, groupSize: qCache.groupSize, bits: qCache.bits, mode: qCache.mode
        )
        if nRepeats > 1 {
            out = out.reshaped([B, nQHeads, L, D])
        }
        return out
    } else {
        let (cachedK, cachedV) = cache.update(keys: keys, values: values)
        return MLXFast.scaledDotProductAttention(
            queries: queries, keys: cachedK, values: cachedV, scale: scale, mask: mask
        )
    }
}
#endif
