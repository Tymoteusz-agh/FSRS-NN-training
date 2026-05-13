#pragma once
/*
 * Plik: nn_model.h
 * Rola: publiczny interfejs modelu TA-GRU. Definiuje konfigurację, układ wag,
 * wynik predykcji i funkcje dostępu do parametrów.
 */

#include <stddef.h>
#include <stdint.h>

#include "nn_data.h"
#include "nn_math.h"
#include "nn_memory.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_MSC_VER)
#define NN_ALIGN_64 __declspec(align(64))
#else
#define NN_ALIGN_64 __attribute__((aligned(64)))
#endif

	typedef struct NN_ModelConfig {
		uint32_t input_dim;
		uint32_t hidden_dim;
		float loss_grade_lambda;
	} NN_ModelConfig;

	typedef struct NN_TAGRUWeights {
		// Wagi bramek GRU: z = update, r = reset, n = kandydat nowego stanu.
		// Wymiary:
		// - W_*: [hidden_dim x input_dim]
		// - U_*: [hidden_dim x hidden_dim]
		// - b_*: [hidden_dim]
		float* W_z;
		float* U_z;
		float* b_z;

		float* W_r;
		float* U_r;
		float* b_r;

		float* W_n;
		float* U_n;
		float* b_n;

		// Wektor zaniku czasu: [hidden_dim]. Im większa wartość, tym szybciej dana składowa pamięci słabnie.
		float* w_decay;

		// Głowa wyjściowa przewidująca stabilność S w dniach z wektora [x; h].
		// Softplus wymusza dodatnią stabilność, bo czas nie może być ujemny.
		float* W_s;
		float* b_s;

		// Głowa ocen, używana warunkowo tylko dla ratingów {2,3,4}.
		// Wymiary: W_g [3 x (input_dim + hidden_dim)], b_g [3].
		float* W_g;
		float* b_g;
	} NN_TAGRUWeights;

	typedef struct NN_Model {
		NN_ModelConfig cfg;
		NN_TAGRUWeights w;
		// Jeden ciągły blok przechowujący wszystkie tablice wag; pamięć należy do areny.
		void* weights_blob;
		size_t weights_f32_count;
	} NN_Model;

	typedef struct NN_ForwardResult {
		float stability_s;
		float recall_prob;
		float loss_recall;
		float loss_grade;
		float loss_total;
		uint8_t predicted_rating;
	} NN_ForwardResult;

	// Inicjalizuje wagi modelu szybkim PRNG i alokuje je z podanej areny.
	// Zwraca false przy błędnej konfiguracji albo braku pamięci.
	bool nn_model_init(NN_Model* model, const NN_ModelConfig* cfg, NN_MemoryArena* arena, uint32_t seed);

	// Wykonuje przejście w przód dla jednej sekwencji karty. Wynik dotyczy ostatniego rekordu,
	// czyli powtórki, której rating model próbuje przewidzieć.
	void nn_model_forward_sequence(const NN_Model* model, const NN_CardSequence* seq, NN_ForwardResult* out);

	// Dostęp do wszystkich trenowalnych parametrów jako ciągłej tablicy float32.
	const float* nn_model_weights_ptr_const(const NN_Model* model);
	float* nn_model_weights_ptr(NN_Model* model);
	size_t nn_model_weights_count_f32(const NN_Model* model);

#ifdef __cplusplus
}
#endif