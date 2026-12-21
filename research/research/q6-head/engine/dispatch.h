#pragma once
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
enum lab_op { LAB_RMS = 1, LAB_DELTA = 2, LAB_Q4 = 4, LAB_PACKED = 8, LAB_Q4K = 16, LAB_Q5K = 32, LAB_Q6K = 64, LAB_Q8 = 128, LAB_DELTA_TILE = 256 };
int lab_use_kernel(enum lab_op op);
void lab_weighted_rms(const float *, const float *, float *, intptr_t, float, int32_t);
void lab_delta_head(const float *, float *, const float *, const float *, const float *, float *,
                    float, float, float, intptr_t);
void lab_delta_tile_128(const float *, float *, const float *, const float *, const float *, float *,
                        const float *, const float *, float, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t);
void lab_packed_q8(int32_t, float *, const void *, const void *, int32_t);
void lab_q6_expanded(int32_t, float *, const void *, const void *, int32_t);
void lab_packed_k(int32_t, int32_t, float *, const void *, const void *, int32_t);
void lab_packed_q4(int32_t, float *, const void *, const void *, int32_t);
void q4_dot2_mojo(size_t, const void *, const void *, const void *, float *);
#ifdef __cplusplus
}
#endif
