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

    enum CodingKeys: String, CodingKey {
        case bits
        case groupSize = "group_size"
        case mode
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

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?
    ) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))
        var q = wq(x).reshaped(B, L, nHeads, headDim).transposed(0, 2, 1, 3)
        var k = wk(x).reshaped(B, L, nKVHeads, headDim).transposed(0, 2, 1, 3)
        let v = wv(x).reshaped(B, L, nKVHeads, headDim).transposed(0, 2, 1, 3)

        let offset = cache?.offset ?? 0
        q = rope(q, offset: offset)
        k = rope(k, offset: offset)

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

    init(hiddenSize: Int, intermediateSize: Int) {
        self._gate.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._up.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._down.wrappedValue = Linear(intermediateSize, hiddenSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        down(silu(gate(x)) * up(x))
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
        cache: KVCache?
    ) -> MLXArray {
        let h = x + attention(inputLayerNorm(x), mask: mask, cache: cache)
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
            return (0..<config.numHiddenLayers).map { _ in KVCacheSimple() }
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
        lastOnly: Bool = false
    ) -> (logits: MLXArray, auxConcat: MLXArray) {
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
        let auxConcat = concatenated(auxList, axis: -1)
        let hOut = lastOnly ? h[0..., (h.dim(1) - 1)..., 0...] : h
        let normed = model.norm(hOut)
        let logits = lmHead != nil ? lmHead!(normed) : model.embedTokens.asLinear(normed)
        return (logits, auxConcat)
    }

    /// Loads top-level `*.safetensors` only (avoiding recursive pickup of `eagle3/weights.safetensors`).
    func loadTopLevelWeights(
        modelDirectory: URL,
        perLayerQuantization: BaseConfiguration.PerLayerQuantization?
    ) throws {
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
        try update(parameters: params, verify: [.all])
        eval(self)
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

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache
    ) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))
        var q = wq(x).reshaped(B, L, nHeads, headDim).transposed(0, 2, 1, 3)
        var k = wk(x).reshaped(B, L, nKVHeads, headDim).transposed(0, 2, 1, 3)
        let v = wv(x).reshaped(B, L, nKVHeads, headDim).transposed(0, 2, 1, 3)

        let offset = cache.offset
        q = rope(q, offset: offset)
        k = rope(k, offset: offset)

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
        cache: KVCache
    ) -> MLXArray {
        let residual = hiddenStates
        let e = inputLayerNorm(inputsEmbeds)
        let h = hiddenNorm(hiddenStates)
        let concatIn = concatenated([e, h], axis: -1)
        let afterAttn = residual + attention(concatIn, mask: mask, cache: cache)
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

        if let q = cfg.quantization {
            quantize(model: self) { path, _ in
                guard weights["\(path).scales"] != nil else { return nil }
                return (groupSize: q.groupSize, bits: q.bits, mode: .affine)
            }
        }
        let params = ModuleParameters.unflattened(weights)
        try update(parameters: params, verify: [.all])
        eval(self)
    }

    func projectAux(_ auxConcat: MLXArray) -> MLXArray {
        fc(auxConcat)
    }

    func step(
        inputsEmbeds: MLXArray,
        hiddenStates: MLXArray,
        cache: KVCache,
        lastOnly: Bool = false
    ) -> (hidden: MLXArray, logits: MLXArray) {
        let mask = createAttentionMask(h: hiddenStates, cache: cache)
        let h = midlayer(inputsEmbeds: inputsEmbeds, hiddenStates: hiddenStates, mask: mask, cache: cache)
        let hOut = lastOnly ? h[0..., (h.dim(1) - 1)..., 0...] : h
        let logits = lmHead(norm(hOut))
        return (hOut, logits)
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
