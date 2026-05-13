#pragma once
/*
 * Plik: nn_math.h
 * Rola: generator XorShift32 oraz funkcje matematyczne używane przez model.
 */

#include <math.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

    typedef struct NN_XorShift32 {
        uint32_t state;
    } NN_XorShift32;

    // Ustawia seed generatora XorShift32; seed 0 zastępuje stałą niezerową.
    static inline void nn_xorshift32_seed(NN_XorShift32* rng, uint32_t seed) {
        rng->state = (seed != 0U) ? seed : 0x9E3779B9U;
    }

    // Generuje kolejną pseudolosową wartość 32-bitową algorytmem XorShift.
    static inline uint32_t nn_xorshift32_next(NN_XorShift32* rng) {
        uint32_t x = rng->state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        rng->state = x;
        return x;
    }

    // Szybkie przybliżenie expf Schraudolpha, używane tam, gdzie mały błąd jest akceptowalny.
    static inline float nn_fast_exp_f32(float x) {
        if (x <= -80.0f) return 0.0f;
        if (x >= 80.0f) x = 80.0f;
        union {
            uint32_t i;
            float f;
        } v;
        v.i = (uint32_t)(12102203.0f * x + 1064866805.0f);
        return v.f;
    }

    // Bezpieczna, monotoniczna eksponenta dla glowy modelu.
    //
    // Schraudolph (powyzej) jest 20-50x szybszy, ale zwraca wynik z bledem 3-4%
    // i moze produkowac wartosci wieksze od 1.0 dla x≈0 lub ujemne dla bardzo
    // ujemnych x. W bramkach GRU (sigmoid/tanh) takie odchylki sa nieszkodliwe
    // — saturacja i tak ucina wartosci. W glowie liczacej recall_prob = exp(-dt/S),
    // patologiczne wartosci p > 1 powoduja log(1-p) → NaN, a gradient
    // `dp/ds = p*dt/s²` propaguje brudne wartosci dalej. Dlatego w warstwie
    // wyjsciowej uzywamy zwyklego expf (z math.h, wlaczone na gorze).
    // Bezpieczne expf z klamrowaniem argumentu, używane tam, gdzie wynik musi być poprawnie skalibrowany.
    static inline float nn_safe_exp_f32(float x) {
        if (x <= -80.0f) return 0.0f;
        if (x >=  80.0f) x = 80.0f;
        return expf(x);
    }

    // Szybki sigmoid oparty o przybliżone exp; wystarcza do bramek GRU.
    static inline float nn_fast_sigmoid_f32(float x) {
        if (x >= 0.0f) {
            float z = nn_fast_exp_f32(-x);
            return 1.0f / (1.0f + z);
        }
        float z = nn_fast_exp_f32(x);
        return z / (1.0f + z);
    }

    // Szybki tanh z saturacją dla dużych wartości wejściowych.
    static inline float nn_fast_tanh_f32(float x) {
        if (x >= 10.0f) return 1.0f;
        if (x <= -10.0f) return -1.0f;
        float s = nn_fast_sigmoid_f32(2.0f * x);
        return 2.0f * s - 1.0f;
    }

#ifdef __cplusplus
}
#endif