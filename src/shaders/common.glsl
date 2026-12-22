// Shared by the kernels: GPU pointers (buffer_device_address), the register layout of the matrix units and the
// element order of matrix inputs.
//
// Matrix layout of gfx12 in wave64, which Vulkan does not specify (cm_layout.comp checks it at startup): lane l holds
// row (A) or column (B, C) l & 15; of the other index, A and B (k) and C (row) hold 8*(l >> 4 & 1) + 4*(l >> 5) + 0..3.
//
// "Swizzled" f16 vectors follow it: within each block of 256 elements, those of a quarter lh = l >> 4 are contiguous,
// four per step of 16: element k is at 64*lh + 4*(k >> 4) + (k & 3), with lh = (k >> 3 & 1) + 2*(k >> 2 & 1).
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer V2 { vec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer V4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer U32 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer U2 { uvec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer U4 { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer U16 { uint16_t v[]; };

vec4 silu(vec4 x) { return x / (1.0 + exp(-x)); }

// four f32 as two words of f16
uvec2 pack4(vec4 v) { return uvec2(packHalf2x16(v.xy), packHalf2x16(v.zw)); }

// index, in groups of 4 elements, of elements 4e..4e+3 of a swizzled vector
uint swz4(uint e) {
    uint lh = ((e >> 1) & 1u) | ((e & 1u) << 1);
    return (e & ~63u) + lh * 16u + ((e >> 2) & 15u);
}
