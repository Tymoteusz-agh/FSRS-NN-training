#define NOMINMAX
#include <Windows.h>

#include "nn_train.h"

#include "nn_bptt.h"
#include "nn_math.h"
#include "nn_memory.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#if defined(_MSC_VER)
#include <float.h>
#endif

static double nn__seconds_between(LARGE_INTEGER freq, LARGE_INTEGER a, LARGE_INTEGER b) {
    return (double)(b.QuadPart - a.QuadPart) / (double)freq.QuadPart;
}

static bool nn__is_finite_f32(float value) {
#if defined(_MSC_VER)
    return !_isnan(value) && _finite(value);
#else
    return isfinite(value);
#endif
}

static void nn__sanitize_decay(NN_Model* model) {
    if (!model || !model->w.w_decay) return;

    const float min_decay = 1e-4f;
    const float max_decay = 4.0f;

    for (uint32_t i = 0; i < model->cfg.hidden_dim; ++i) {
        float v = model->w.w_decay[i];
        if (!nn__is_finite_f32(v)) v = min_decay;
        if (v < min_decay) v = min_decay;
        if (v > max_decay) v = max_decay;
        model->w.w_decay[i] = v;
    }
}

bool nn_train_run(const NN_DataView* view,
    NN_Model* model,
    NN_AdamW* opt,
    const NN_TrainConfig* cfg) {
    if (!view || !view->records || !model || !opt || !cfg) return false;
    if (!model->weights_blob || model->weights_f32_count == 0u) return false;

    NN_MemoryArena scratch;
    if (!nn_arena_init(&scratch, 256u * 1024u * 1024u)) return false;

    LARGE_INTEGER freq;
    QueryPerformanceFrequency(&freq);

    LARGE_INTEGER total_start;
    QueryPerformanceCounter(&total_start);

    uint64_t global_step = 0u;
    double ema = 0.0;
    bool ema_init = false;

    for (uint32_t epoch = 0; epoch < cfg->epochs; ++epoch) {
        size_t pos = 0u;
        uint32_t epoch_seq = 0u;

        LARGE_INTEGER log_start;
        QueryPerformanceCounter(&log_start);
        uint64_t log_start_step = global_step;

        NN_CardSequence seq;
        while (nn_data_next_sequence(view, &pos, &seq)) {
            if (cfg->max_seqs_per_epoch != 0u && epoch_seq >= cfg->max_seqs_per_epoch) break;

            nn_arena_reset(&scratch);
            float* grads = (float*)nn_arena_alloc_aligned(&scratch,
                model->weights_f32_count * sizeof(float),
                64u);
            if (!grads) {
                nn_arena_destroy(&scratch);
                return false;
            }
            memset(grads, 0, model->weights_f32_count * sizeof(float));

            float loss_total = 0.0f;
            nn__sanitize_decay(model);
            nn_bptt_sequence(model, &seq, grads, &scratch, &loss_total);

            if (!nn__is_finite_f32(loss_total)) {
                const NN_FSRSRecord* last = &seq.start[seq.length - 1u];
                fwprintf(stderr,
                    L"[train] non-finite loss at epoch=%u step=%llu card=%u len=%u rating=%u\n",
                    epoch + 1u,
                    (unsigned long long)(global_step + 1u),
                    (unsigned)seq.card_idx,
                    (unsigned)seq.length,
                    (unsigned)last->rating);
                nn_arena_destroy(&scratch);
                return false;
            }

            float grad_norm = nn_grad_global_l2_norm(grads, model->weights_f32_count);
            if (!nn__is_finite_f32(grad_norm)) {
                fwprintf(stderr,
                    L"[train] non-finite gradient at epoch=%u step=%llu card=%u len=%u\n",
                    epoch + 1u,
                    (unsigned long long)(global_step + 1u),
                    (unsigned)seq.card_idx,
                    (unsigned)seq.length);
                nn_arena_destroy(&scratch);
                return false;
            }

            nn_adamw_step(opt, (float*)model->weights_blob, grads);
            nn__sanitize_decay(model);

            global_step += 1u;
            epoch_seq += 1u;

            if (!ema_init) {
                ema = (double)loss_total;
                ema_init = true;
            } else {
                ema = cfg->train_ema_beta * ema + (1.0 - cfg->train_ema_beta) * (double)loss_total;
            }

            if (cfg->log_every_seqs != 0u && (global_step % cfg->log_every_seqs) == 0u) {
                LARGE_INTEGER now;
                QueryPerformanceCounter(&now);

                double elapsed = nn__seconds_between(freq, log_start, now);
                uint64_t steps_done = global_step - log_start_step;
                double seq_per_sec = (elapsed > 0.0) ? ((double)steps_done / elapsed) : 0.0;

                fwprintf(stdout,
                    L"[train] epoch=%u step=%llu loss=%.6f ema=%.6f grad=%.4f seq/s=%.1f\n",
                    epoch + 1u,
                    (unsigned long long)global_step,
                    (double)loss_total,
                    ema,
                    (double)grad_norm,
                    seq_per_sec);
                fflush(stdout);

                log_start = now;
                log_start_step = global_step;
            }
        }

        fwprintf(stdout,
            L"[train] finished epoch=%u sequences=%u total_step=%llu\n",
            epoch + 1u,
            epoch_seq,
            (unsigned long long)global_step);
        fflush(stdout);
    }

    LARGE_INTEGER total_end;
    QueryPerformanceCounter(&total_end);
    fwprintf(stdout,
        L"[train] done steps=%llu time=%.1fs\n",
        (unsigned long long)global_step,
        nn__seconds_between(freq, total_start, total_end));

    nn_arena_destroy(&scratch);
    return true;
}
