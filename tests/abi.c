#include "orvex/abi.h"
#include <math.h>

int main(void) {
    float x[] = {1, 2, 3, 4}, y[4], loss;
    int32_t bad[] = {-1, 0};
    char source[4];
    orvex_init();
    if (orvex_matmul_f32(x, x, y, 2, 2, 2) != ORVX_OK || fabsf(y[3] - 22.f) > 1e-5f) return 1;
    if (orvex_cross_entropy_f32(x, bad, &loss, 2, 2) != ORVX_ERR_INVALID) return 2;
    if (orvex_conv2d_f32(x, x, NULL, y, 1, 1, 2, 2, 1, 1, 1, 0, 0) != ORVX_ERR_INVALID) return 3;
    if (orvex_emit_kernel(ORVX_BACKEND_METAL, source, sizeof(source)) != ORVX_ERR_INVALID) return 4;
    return 0;
}
