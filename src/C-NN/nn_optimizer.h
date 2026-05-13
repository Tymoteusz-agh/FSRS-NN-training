#pragma once
/*
 * Plik: nn_optimizer.h
 * Rola: konfiguracja i interfejs optymalizatora AdamW używanego do aktualizacji wag modelu.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "nn_memory.h"

#ifdef __cplusplus
extern "C" {
#endif

	typedef struct NN_AdamWConfig {
		float learning_rate;
		float beta1;
		float beta2;
		float epsilon;
		float weight_decay;
		float grad_clip_norm;
	} NN_AdamWConfig;

	typedef struct NN_AdamW {
		NN_AdamWConfig cfg;
		float* m;
		float* v;
		uint64_t step;
		size_t param_count;
	} NN_AdamW;

	// Inicjalizuje stan AdamW, czyli bufory momentów m i v dla każdego parametru.
	bool nn_adamw_init(NN_AdamW* opt, const NN_AdamWConfig* cfg, size_t param_count, NN_MemoryArena* arena);

	// Zeruje bufory m/v i resetuje licznik kroków.
	void nn_adamw_reset(NN_AdamW* opt);

	// Przycina gradient globalną normą L2 (jeśli włączone), a potem wykonuje aktualizację AdamW in-place.
	// params i grads muszą mieć param_count elementów.
	void nn_adamw_step(NN_AdamW* opt, float* params, float* grads);

	// Liczy globalną normę L2 gradientów.
	float nn_grad_global_l2_norm(const float* grads, size_t n);

#ifdef __cplusplus
}
#endif
