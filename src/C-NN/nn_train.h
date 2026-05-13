#pragma once
/*
 * Plik: nn_train.h
 * Rola: minimalna konfiguracja i interfejs prostej petli treningowej.
 */

#include <stdbool.h>
#include <stdint.h>

#include "nn_data.h"
#include "nn_model.h"
#include "nn_optimizer.h"

#ifdef __cplusplus
extern "C" {
#endif

    typedef struct NN_TrainConfig {
        uint32_t epochs;
        uint32_t log_every_seqs;
        double train_ema_beta;
        uint32_t rng_seed;
        uint32_t max_seqs_per_epoch;
    } NN_TrainConfig;

    bool nn_train_run(const NN_DataView* view,
        NN_Model* model,
        NN_AdamW* opt,
        const NN_TrainConfig* cfg);

#ifdef __cplusplus
}
#endif
