#include <metal_stdlib>
using namespace metal;

template <typename T>
void store_rgb(float3 rgb, device T *output, constant uint4 &geometry,
               constant float4 *normalization, uint i) {
    rgb = (rgb - normalization[0].xyz) / normalization[1].xyz;
    uint pixels = geometry.x * geometry.y;
    if (geometry.z == 0) {
        output[i] = T(rgb.x);
        output[pixels + i] = T(rgb.y);
        output[2 * pixels + i] = T(rgb.z);
    } else {
        output[3 * i] = T(rgb.x);
        output[3 * i + 1] = T(rgb.y);
        output[3 * i + 2] = T(rgb.z);
    }
}

#define INGEST_TEXTURE(NAME, T) \
kernel void NAME(texture2d<float, access::read> image [[texture(0)]], \
                 device T *output [[buffer(1)]], \
                 constant uint4 &geometry [[buffer(2)]], \
                 constant float4 *normalization [[buffer(3)]], \
                 uint i [[thread_position_in_grid]]) { \
    if (i >= geometry.x * geometry.y) return; \
    float3 rgb = image.read(uint2(i % geometry.x, i / geometry.x)).xyz; \
    store_rgb(rgb, output, geometry, normalization, i); \
}

#define INGEST_RGBA8(NAME, T) \
kernel void NAME(device const uchar4 *image [[buffer(0)]], \
                 device T *output [[buffer(1)]], \
                 constant uint4 &geometry [[buffer(2)]], \
                 constant float4 *normalization [[buffer(3)]], \
                 uint i [[thread_position_in_grid]]) { \
    if (i >= geometry.x * geometry.y) return; \
    float3 rgb = float3(image[i].xyz) / 255.0f; \
    store_rgb(rgb, output, geometry, normalization, i); \
}

INGEST_TEXTURE(texture_ingest_f16, half)
INGEST_TEXTURE(texture_ingest_f32, float)
INGEST_RGBA8(rgba8_ingest_f16, half)
INGEST_RGBA8(rgba8_ingest_f32, float)
