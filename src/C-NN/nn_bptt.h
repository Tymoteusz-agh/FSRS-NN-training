#pragma once
/*
 * Plik: nn_bptt.h
 * Rola: Backpropagation Through Time dla jednej sekwencji karty.
 */

#include "nn_data.h"
#include "nn_memory.h"
#include "nn_model.h"

#ifdef __cplusplus
extern "C" {
#endif

    void nn_bptt_sequence(const NN_Model* model,
        const NN_CardSequence* seq,
        float* grads_blob,
        NN_MemoryArena* scratch_arena,
        float* out_loss_total);

#ifdef __cplusplus
}
#endif
