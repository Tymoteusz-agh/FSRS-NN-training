#include "nn_optimizer.h"
/*
 * Plik: nn_optimizer.c
 * Rola: implementacja AdamW, czyli algorytmu aktualizacji wag na podstawie gradientów.
 *
 * AdamW przechowuje średnią gradientu i średnią kwadratu gradientu, a weight decay
 * stosuje osobno od samego gradientu. To zwykle stabilniejsze niż zwykły SGD.
 */

#include <math.h>
#include <string.h>

#if defined(_MSC_VER)
#include <float.h>
#endif

// Liczy globalną normę L2 gradientu metodą odporną na przepełnienia i niedomiar.
float nn_grad_global_l2_norm(const float* grads, size_t n) {
    if (!grads || n == 0u) return 0.0f;

    // Stabilna akumulacja normy L2, żeby uniknąć overflow/underflow:
    // https://www.netlib.org/lapack/lug/node75.html (skalowana suma kwadratów).
    double scale = 0.0;
    double ssq = 1.0;

    for (size_t i = 0; i < n; ++i) {
        float gf = grads[i];
#if defined(_MSC_VER)
        if (_isnan(gf) || !_finite(gf)) {
            return (float)NAN;
        }
#else
        if (!isfinite(gf)) {
            return (float)NAN;
        }
#endif

        double x = fabs((double)gf);
        if (x != 0.0) {
            if (scale < x) {
                double r = scale / x;
                ssq = 1.0 + ssq * r * r;
                scale = x;
            }
            else {
                double r = x / scale;
                ssq += r * r;
            }
        }
    }

    return (float)(scale * sqrt(ssq));
}

// Przygotowuje optymalizator: alokuje momenty pierwszego i drugiego rzędu dla wszystkich wag.
bool nn_adamw_init(NN_AdamW* opt, const NN_AdamWConfig* cfg, size_t param_count, NN_MemoryArena* arena) {
    if (!opt || !cfg || !arena || param_count == 0u) return false;
    memset(opt, 0, sizeof(*opt));
    opt->cfg = *cfg;
    opt->param_count = param_count;
    opt->step = 0u;

    size_t bytes = param_count * sizeof(float);
    opt->m = (float*)nn_arena_alloc_aligned(arena, bytes, 64u);
    opt->v = (float*)nn_arena_alloc_aligned(arena, bytes, 64u);
    if (!opt->m || !opt->v) return false;
    memset(opt->m, 0, bytes);
    memset(opt->v, 0, bytes);
    return true;
}

// Resetuje stan optymalizatora, ale nie zmienia konfiguracji ani liczby parametrów.
void nn_adamw_reset(NN_AdamW* opt) {
    if (!opt || !opt->m || !opt->v) return;
    memset(opt->m, 0, opt->param_count * sizeof(float));
    memset(opt->v, 0, opt->param_count * sizeof(float));
    opt->step = 0u;
}

// Wykonuje pojedynczy krok AdamW: clipping gradientu, bias correction, aktualizacja wag.
void nn_adamw_step(NN_AdamW* opt, float* params, float* grads) {
    if (!opt || !params || !grads || opt->param_count == 0u) return;

    const float lr = opt->cfg.learning_rate;
    const float b1 = opt->cfg.beta1;
    const float b2 = opt->cfg.beta2;
    const float eps = opt->cfg.epsilon;
    const float wd = opt->cfg.weight_decay;

    float clip = opt->cfg.grad_clip_norm;
    float scale = 1.0f;
    if (clip > 0.0f) {
        float norm = nn_grad_global_l2_norm(grads, opt->param_count);
        if (norm > clip && norm > 0.0f) {
            scale = clip / norm;
        }
    }

    opt->step += 1u;
    uint64_t t = opt->step;

    // Korekcja biasu momentów: na początku m i v są zaniżone, bo startują od zera.
    float b1t = 1.0f - powf(b1, (float)t);
    float b2t = 1.0f - powf(b2, (float)t);
    float inv_b1t = (b1t > 0.0f) ? (1.0f / b1t) : 1.0f;
    float inv_b2t = (b2t > 0.0f) ? (1.0f / b2t) : 1.0f;

    for (size_t i = 0; i < opt->param_count; ++i) {
        float g = grads[i] * scale;

        float mi = opt->m[i] = b1 * opt->m[i] + (1.0f - b1) * g;
        float vi = opt->v[i] = b2 * opt->v[i] + (1.0f - b2) * (g * g);

        float m_hat = mi * inv_b1t;
        float v_hat = vi * inv_b2t;

        // AdamW: weight decay jest odłączony od gradientu i działa bezpośrednio na wagę.
        params[i] -= lr * (m_hat / (sqrtf(v_hat) + eps) + wd * params[i]);
    }
}
