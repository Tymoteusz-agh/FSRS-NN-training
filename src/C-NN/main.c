#define NOMINMAX
#include <Windows.h>

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#include "nn_data.h"
#include "nn_memory.h"
#include "nn_model.h"
#include "nn_optimizer.h"
#include "nn_train.h"

typedef struct NN_CheckpointHeader {
    char magic[4];
    uint32_t version;
    NN_ModelConfig model_cfg;
    uint32_t reserved0;
    uint64_t weights_f32_count;
    uint64_t global_step_seq;
    uint32_t epoch;
    uint32_t split_seed;
    uint32_t rng_seed;
    NN_AdamWConfig opt_cfg;
    uint32_t reserved1;
    uint64_t optimizer_step;
} NN_CheckpointHeader;

typedef struct NN_EvalStats {
    double sum_loss_total;
    double sum_loss_recall;
    double sum_loss_grade;
    uint64_t seq_count;
    uint64_t recall_correct;
    uint64_t grade_count;
    uint64_t grade_correct;
} NN_EvalStats;

static bool nn__arg_equals(const wchar_t* a, const wchar_t* b) {
    return (a && b) ? (wcscmp(a, b) == 0) : false;
}

static bool nn__is_flag(const wchar_t* arg) {
    return arg && arg[0] == L'-' && arg[1] == L'-';
}

static const wchar_t* nn__get_arg_value(int argc, wchar_t** argv, const wchar_t* key) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (nn__arg_equals(argv[i], key)) return argv[i + 1];
    }
    return NULL;
}

static bool nn__has_flag(int argc, wchar_t** argv, const wchar_t* flag) {
    for (int i = 1; i < argc; ++i) {
        if (nn__arg_equals(argv[i], flag)) return true;
    }
    return false;
}

static uint32_t nn__get_arg_u32(int argc, wchar_t** argv, const wchar_t* key, uint32_t def) {
    const wchar_t* value = nn__get_arg_value(argc, argv, key);
    if (!value) return def;

    wchar_t* end = NULL;
    unsigned long parsed = wcstoul(value, &end, 10);
    return (end == value) ? def : (uint32_t)parsed;
}

static float nn__get_arg_f32(int argc, wchar_t** argv, const wchar_t* key, float def) {
    const wchar_t* value = nn__get_arg_value(argc, argv, key);
    if (!value) return def;

    wchar_t* end = NULL;
    double parsed = wcstod(value, &end);
    return (end == value) ? def : (float)parsed;
}

static const wchar_t* nn__get_data_path(int argc, wchar_t** argv) {
    const wchar_t* from_flag = nn__get_arg_value(argc, argv, L"--data");
    if (from_flag) return from_flag;

    for (int i = 1; i < argc; ++i) {
        if (!nn__is_flag(argv[i])) return argv[i];
        if (i + 1 < argc && nn__get_arg_value(argc, argv, argv[i]) == argv[i + 1]) ++i;
    }

    return L"neuro_fsrs_data.bin";
}

static uint32_t nn__make_seed(void) {
    LARGE_INTEGER qpc;
    QueryPerformanceCounter(&qpc); // Czas do nano sekund (systemowy czas sprzętu)

    uint32_t seed = (uint32_t)(qpc.QuadPart ^ (qpc.QuadPart >> 32));
    seed ^= (uint32_t)GetCurrentProcessId() * 0x9E3779B9u;
    return seed ? seed : 1u;
}

static double nn__seconds_between(LARGE_INTEGER freq, LARGE_INTEGER a, LARGE_INTEGER b) {
    return (double)(b.QuadPart - a.QuadPart) / (double)freq.QuadPart;
}

static void nn__print_help(void) {
    fwprintf(stdout,
        L"Usage:\n"
        L"  nn.exe --data <path> [training options]\n"
        L"  nn.exe --eval --data <path> --checkpoint <checkpoint.bin>\n"
        L"\n"
        L"Training options:\n"
        L"  --data <path>              dataset path (default: neuro_fsrs_data.bin)\n"
        L"  --epochs <n>               number of epochs (default: 3)\n"
        L"  --lr <float>               learning rate (default: 1e-3)\n"
        L"  --seed <u32>               random seed (default: generated)\n"
        L"  --log-every <n>            log every N trained sequences (default: 2000)\n"
        L"  --max-seqs-per-epoch <n>   limit sequences per epoch (0 = no limit)\n"
        L"\n"
        L"Eval options:\n"
        L"  --eval                     evaluate checkpoint on dataset\n"
        L"  --checkpoint <path>        checkpoint.bin with model weights\n"
        L"  --max-seqs <n>             limit evaluated sequences (0 = no limit)\n"
        L"  --help                     show this help\n");
}

static bool nn__load_checkpoint_weights(const wchar_t* path,
    NN_Model* model,
    NN_MemoryArena* arena,
    NN_CheckpointHeader* out_header) {
    if (!path || !model || !arena) return false;

    FILE* fp = NULL;
    if (_wfopen_s(&fp, path, L"rb") != 0 || !fp) return false;

    NN_CheckpointHeader header;
    if (fread(&header, sizeof(header), 1u, fp) != 1u) {
        fclose(fp);
        return false;
    }

    if (memcmp(header.magic, "NNCK", 4u) != 0 || header.version != 1u) {
        fclose(fp);
        return false;
    }

    if (!nn_model_init(model, &header.model_cfg, arena, header.rng_seed)) {
        fclose(fp);
        return false;
    }

    if ((uint64_t)model->weights_f32_count != header.weights_f32_count) {
        fclose(fp);
        return false;
    }

    size_t n = model->weights_f32_count;
    if (fread(model->weights_blob, sizeof(float), n, fp) != n) {
        fclose(fp);
        return false;
    }

    fclose(fp);
    if (out_header) *out_header = header;
    return true;
}

static bool nn__run_eval(const NN_DataView* view, const NN_Model* model, uint32_t max_seqs, NN_EvalStats* out) {
    if (!view || !model || !out) return false;
    memset(out, 0, sizeof(*out));

    size_t pos = 0u;
    NN_CardSequence seq;
    while (nn_data_next_sequence(view, &pos, &seq)) {
        if (max_seqs != 0u && out->seq_count >= (uint64_t)max_seqs) break;

        NN_ForwardResult result;
        nn_model_forward_sequence(model, &seq, &result);

        const uint8_t rating = seq.start[seq.length - 1u].rating;
        const bool recall_target = rating >= 2u;
        const bool recall_pred = result.recall_prob >= 0.5f;

        out->sum_loss_total += (double)result.loss_total;
        out->sum_loss_recall += (double)result.loss_recall;
        out->sum_loss_grade += (double)result.loss_grade;
        out->seq_count += 1u;

        if (recall_target == recall_pred) out->recall_correct += 1u;
        if (recall_target) {
            out->grade_count += 1u;
            if (result.predicted_rating == rating) out->grade_correct += 1u;
        }
    }

    return out->seq_count > 0u;
}

static bool nn__open_dataset(const wchar_t* data_path, NN_MappedFile* mapped, NN_DataView* view) {
    if (!nn_mapped_file_open_wide(data_path, mapped)) {
        fwprintf(stderr, L"Failed to open dataset: %ls\n", data_path);
        return false;
    }

    if ((mapped->size_bytes % sizeof(NN_FSRSRecord)) != 0u) {
        fwprintf(stderr,
            L"Invalid dataset size: %zu bytes is not a multiple of %zu.\n",
            mapped->size_bytes,
            sizeof(NN_FSRSRecord));
        nn_mapped_file_close(mapped);
        return false;
    }

    view->records = (const NN_FSRSRecord*)mapped->data;
    view->record_count = mapped->size_bytes / sizeof(NN_FSRSRecord);
    return true;
}

int wmain(int argc, wchar_t** argv) {
    if (nn__has_flag(argc, argv, L"--help") || nn__has_flag(argc, argv, L"-h")) {
        nn__print_help();
        return 0;
    }

    const wchar_t* data_path = nn__get_data_path(argc, argv);

    NN_MappedFile mapped;
    NN_DataView view;
    memset(&mapped, 0, sizeof(mapped));
    memset(&view, 0, sizeof(view));
    if (!nn__open_dataset(data_path, &mapped, &view)) return 1;

    fwprintf(stdout, L"Dataset: %ls\n", data_path);
    fwprintf(stdout, L"Records: %zu\n", view.record_count);

    NN_MemoryArena arena;
    if (!nn_arena_init(&arena, 128u * 1024u * 1024u)) {
        fwprintf(stderr, L"Failed to allocate model arena.\n");
        nn_mapped_file_close(&mapped);
        return 1;
    }

    if (nn__has_flag(argc, argv, L"--eval")) {
        const wchar_t* checkpoint_path = nn__get_arg_value(argc, argv, L"--checkpoint");
        if (!checkpoint_path) {
            fwprintf(stderr, L"Missing required --checkpoint <path> for --eval.\n");
            nn_arena_destroy(&arena);
            nn_mapped_file_close(&mapped);
            return 1;
        }

        NN_Model model;
        NN_CheckpointHeader header;
        memset(&model, 0, sizeof(model));
        memset(&header, 0, sizeof(header));
        if (!nn__load_checkpoint_weights(checkpoint_path, &model, &arena, &header)) {
            fwprintf(stderr, L"Failed to load checkpoint: %ls\n", checkpoint_path);
            nn_arena_destroy(&arena);
            nn_mapped_file_close(&mapped);
            return 1;
        }

        const uint32_t max_seqs = nn__get_arg_u32(argc, argv, L"--max-seqs", 0u);
        fwprintf(stdout,
            L"Checkpoint: %ls\n"
            L"Checkpoint step=%llu epoch=%u input_dim=%u hidden_dim=%u weights=%llu\n",
            checkpoint_path,
            (unsigned long long)header.global_step_seq,
            header.epoch,
            model.cfg.input_dim,
            model.cfg.hidden_dim,
            (unsigned long long)header.weights_f32_count);

        LARGE_INTEGER freq;
        LARGE_INTEGER start;
        LARGE_INTEGER end;
        QueryPerformanceFrequency(&freq);
        QueryPerformanceCounter(&start);

        NN_EvalStats stats;
        if (!nn__run_eval(&view, &model, max_seqs, &stats)) {
            fwprintf(stderr, L"Evaluation failed or dataset has no sequences.\n");
            nn_arena_destroy(&arena);
            nn_mapped_file_close(&mapped);
            return 1;
        }

        QueryPerformanceCounter(&end);
        double seconds = nn__seconds_between(freq, start, end);
        double recall_acc = 100.0 * (double)stats.recall_correct / (double)stats.seq_count;
        double grade_acc = stats.grade_count
            ? 100.0 * (double)stats.grade_correct / (double)stats.grade_count
            : 0.0;

        fwprintf(stdout,
            L"\n=== Eval result ===\n"
            L"Sequences: %llu\n"
            L"Avg loss total:  %.6f\n"
            L"Avg loss recall: %.6f\n"
            L"Avg loss grade:  %.6f\n"
            L"Recall accuracy: %.2f%%\n"
            L"Grade accuracy:  %.2f%% (%llu remembered cards)\n"
            L"Speed: %.1f seq/s\n",
            (unsigned long long)stats.seq_count,
            stats.sum_loss_total / (double)stats.seq_count,
            stats.sum_loss_recall / (double)stats.seq_count,
            stats.sum_loss_grade / (double)stats.seq_count,
            recall_acc,
            grade_acc,
            (unsigned long long)stats.grade_count,
            seconds > 0.0 ? (double)stats.seq_count / seconds : 0.0);

        nn_arena_destroy(&arena);
        nn_mapped_file_close(&mapped);
        return 0;
    }

    const uint32_t seed = nn__get_arg_u32(argc, argv, L"--seed", nn__make_seed());
    const float learning_rate = nn__get_arg_f32(argc, argv, L"--lr", 1e-3f);

    NN_ModelConfig model_cfg;
    model_cfg.input_dim = 14u;
    model_cfg.hidden_dim = 64u;
    model_cfg.loss_grade_lambda = 0.3f;

    NN_Model model;
    memset(&model, 0, sizeof(model));
    if (!nn_model_init(&model, &model_cfg, &arena, seed)) {
        fwprintf(stderr, L"Failed to initialize model.\n");
        nn_arena_destroy(&arena);
        nn_mapped_file_close(&mapped);
        return 1;
    }

    NN_AdamWConfig opt_cfg;
    opt_cfg.learning_rate = learning_rate;
    opt_cfg.beta1 = 0.9f;
    opt_cfg.beta2 = 0.999f;
    opt_cfg.epsilon = 1e-8f;
    opt_cfg.weight_decay = 0.01f;
    opt_cfg.grad_clip_norm = 1.0f;

    NN_AdamW opt;
    memset(&opt, 0, sizeof(opt));
    if (!nn_adamw_init(&opt, &opt_cfg, model.weights_f32_count, &arena)) {
        fwprintf(stderr, L"Failed to initialize optimizer.\n");
        nn_arena_destroy(&arena);
        nn_mapped_file_close(&mapped);
        return 1;
    }

    NN_TrainConfig train_cfg;
    memset(&train_cfg, 0, sizeof(train_cfg));
    train_cfg.epochs = nn__get_arg_u32(argc, argv, L"--epochs", 3u);
    train_cfg.log_every_seqs = nn__get_arg_u32(argc, argv, L"--log-every", 2000u);
    train_cfg.train_ema_beta = 0.98;
    train_cfg.rng_seed = seed ^ 0xB5297A4Du;
    train_cfg.max_seqs_per_epoch = nn__get_arg_u32(argc, argv, L"--max-seqs-per-epoch", 0u);

    fwprintf(stdout,
        L"Training: epochs=%u input_dim=%u hidden_dim=%u lr=%g seed=%u\n",
        train_cfg.epochs,
        model.cfg.input_dim,
        model.cfg.hidden_dim,
        (double)learning_rate,
        seed);

    bool ok = nn_train_run(&view, &model, &opt, &train_cfg);

    nn_arena_destroy(&arena);
    nn_mapped_file_close(&mapped);

    if (!ok) {
        fwprintf(stderr, L"Training failed.\n");
        return 1;
    }

    return 0;
}
