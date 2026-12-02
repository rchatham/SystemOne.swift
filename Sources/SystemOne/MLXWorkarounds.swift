import MLX

/// Stand-ins for MLX operations that misbehave at the pinned mlx-swift.
package enum MLXWorkarounds {
    /// `MLXFast.layerNorm` that stays on the CPU when the default device is
    /// the CPU.
    ///
    /// MLX 0.31's CPU layer norm creates one of its multiplies without a
    /// stream, so that multiply runs on the GPU and every CPU layer norm
    /// commits a Metal command buffer (ml-explore/mlx#4659, fixed in MLX
    /// 0.32.4, which mlx-swift 0.33.0 ships). On the CPU this repeats MLX's
    /// arithmetic with every step on the default stream, so the values are
    /// the same; on the GPU it is MLX's own kernel. Delete it when the pin
    /// reaches mlx-swift 0.33.0.
    package static func layerNorm(
        _ x: MLXArray, weight: MLXArray? = nil, bias: MLXArray? = nil, eps: Float
    ) -> MLXArray {
        guard Device.defaultDevice().deviceType == .cpu else {
            return MLXFast.layerNorm(x, weight: weight, bias: bias, eps: eps)
        }
        // MLX normalizes in float32, casts to the output type, and applies the
        // weight and bias in that type. A bias alone does not widen it.
        var outputType = x.dtype
        if let weight {
            outputType = promoted(outputType, weight.dtype)
            if let bias { outputType = promoted(outputType, bias.dtype) }
        }
        let wide = x.asType(.float32)
        let centered = wide - mean(wide, axis: -1, keepDims: true)
        let variance = mean(square(centered), axis: -1, keepDims: true)
        var normalized = (centered * rsqrt(variance + MLXArray(eps))).asType(outputType)
        if let weight { normalized = normalized * weight.asType(outputType) }
        if let bias { normalized = normalized + bias.asType(outputType) }
        return normalized
    }

    /// MLX's `result_type` for two floating types.
    private static func promoted(_ a: DType, _ b: DType) -> DType {
        if a == b { return a }
        if a == .float64 || b == .float64 { return .float64 }
        return .float32
    }
}
