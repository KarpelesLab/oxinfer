#!/bin/sh
# Recompiles the Vulkan backend's compute shaders (src/vulkan/*.comp) into the SPIR-V that is
# checked in next to them and embedded in the binary (src/vulkan.rs), so that building oxinfer
# needs no shader compiler. Needs glslc (shaderc); run from the repository root after editing
# a shader, and commit the .spv files with it.
set -e
for f in bf16 q8 q4 q4a gguf f16 iq; do
    def=$(echo "$f" | tr a-z A-Z)
    for kernel in gemm gemv; do
        glslc -O --target-env=vulkan1.0 -fshader-stage=compute "-DFMT_$def" "src/vulkan/$kernel.comp" -o "src/vulkan/${kernel}_$f.spv"
    done
done
glslc -O --target-env=vulkan1.0 -fshader-stage=compute src/vulkan/decode.comp -o src/vulkan/decode.spv
glslc -O --target-env=vulkan1.0 -fshader-stage=compute -DKV_HALF src/vulkan/decode.comp -o src/vulkan/decode_half.spv
glslc -O --target-env=vulkan1.0 -fshader-stage=compute src/vulkan/gdn.comp -o src/vulkan/gdn.spv
glslc -O --target-env=vulkan1.0 -fshader-stage=compute src/vulkan/lora.comp -o src/vulkan/lora.spv
for f in gguf iq; do
    def=$(echo "$f" | tr a-z A-Z)
    glslc -O --target-env=vulkan1.0 -fshader-stage=compute "-DFMT_$def" src/vulkan/routed.comp -o "src/vulkan/routed_${f}.spv"
    glslc -O --target-env=vulkan1.0 -fshader-stage=compute "-DFMT_$def" src/vulkan/grouped.comp -o "src/vulkan/grouped_${f}.spv"
done
glslc -O --target-env=vulkan1.0 -fshader-stage=compute src/vulkan/moe.comp -o src/vulkan/moe.spv
