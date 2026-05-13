/*
 * Plik: nn_model.c
 * Rola: implementacja forward pass modelu TA-GRU, czyli obliczania predykcji bez aktualizacji wag.
 *
 * Model przetwarza historię powtórek karty przez bramki GRU, osłabia stan ukryty
 * zależnie od upływu czasu i z głowy wyjściowej przewiduje stabilność pamięci oraz ocenę.
 */

#define NOMINMAX
#include "nn_model.h"

#include "nn_features.h"

#include <math.h>
#include <string.h>

#if defined(_MSC_VER)
#include <immintrin.h>
#endif

// Zwraca losową liczbę z przedziału [0, 1) na podstawie generatora XorShift32.
static float nn__rand_uniform_0_1(NN_XorShift32* rng) {
    uint32_t u = nn_xorshift32_next(rng);
    return (float)u / 4294967296.0f;
}

// Liczy granicę inicjalizacji Xavier/Glorot dla macierzy o zadanej liczbie wejść i wyjść.
static float nn__xavier_limit(uint32_t n_in, uint32_t n_out) {
    float denom = (float)(n_in + n_out);
    if (denom <= 0.0f) return 0.0f;
    // Glorot uniform: limit = sqrt(6/(n_in+n_out)).
    return sqrtf(6.0f / denom);
}

// Wypełnia tablicę wartościami losowymi z zakresu [-limit, limit].
static void nn__init_uniform(float* dst, size_t n, float limit, NN_XorShift32* rng) {
    for (size_t i = 0; i < n; ++i) {
        float r = nn__rand_uniform_0_1(rng);
        dst[i] = (2.0f * r - 1.0f) * limit;
    }
}

// Zeruje tablicę floatów; używane głównie do biasów.
static void nn__init_zeros(float* dst, size_t n) {
    memset(dst, 0, n * sizeof(float));
}

// Stabilna funkcja softplus, która zamienia dowolny wynik liniowy na dodatnią stabilność.
static float nn__softplus(float x) {
    // softplus(x) = log(1 + exp(x)).
    // W glowie potrzebujemy poprawnego matematycznie wyniku — uzywamy bezpiecznego
    // expf zamiast Schraudolpha. Koszt: jedno wywolanie libm na sekwencje.
    if (x > 20.0f) return x;
    float ex = nn_safe_exp_f32(x);
    return logf(1.0f + ex);
}

// Dodaje do wektora `out` wynik mnożenia macierzy przez wektor przy niestandardowym stride wiersza.
static void nn__matvec_acc_ld(const float* W, uint32_t rows_used, uint32_t ld, uint32_t cols_used, const float* x, float* out) {
    // W jest w układzie row-major, a ld oznacza pełną szerokość wiersza w pamięci.
    // Dzięki temu można liczyć tylko używaną część macierzy bez kopiowania jej do mniejszego bufora.
    for (uint32_t i = 0; i < rows_used; ++i) {
        const float* row = W + (size_t)i * ld;
        float sum = out[i];
        for (uint32_t j = 0; j < cols_used; ++j) {
            sum += row[j] * x[j];
        }
        out[i] = sum;
    }
}

// Aplikuje sigmoid do każdego elementu wektora.
static void nn__vec_sigmoid(float* v, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) v[i] = nn_fast_sigmoid_f32(v[i]);
}

// Aplikuje tanh do każdego elementu wektora.
static void nn__vec_tanh(float* v, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) v[i] = nn_fast_tanh_f32(v[i]);
}

// Liczy iloczyn skalarny dwóch wektorów.
static float nn__dot(const float* a, const float* b, uint32_t n) {
    float s = 0.0f;
    for (uint32_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

// Liczy log-loss dla predykcji pamiętania: rating 1 oznacza zapomnienie, rating 2..4 oznacza pamiętanie.
static float nn__recall_log_loss(float p, uint8_t rating) {
    // Cel pamiętania: rating==1 -> zapomniał, rating>=2 -> pamiętał.
    float y = (rating >= 2u) ? 1.0f : 0.0f;
    float eps = 1e-7f;
    if (p < eps) p = eps;
    if (p > 1.0f - eps) p = 1.0f - eps;
    return -(y * logf(p) + (1.0f - y) * logf(1.0f - p));
}

// Stabilny softmax dla trzech klas ocen {Hard, Good, Easy}.
static void nn__softmax3(const float logits[3], float probs[3]) {
    float m = logits[0];
    if (logits[1] > m) m = logits[1];
    if (logits[2] > m) m = logits[2];
    // Odejmujemy maksimum, żeby exp nie przepełnił się przy dużych logitach.
    float e0 = nn_safe_exp_f32(logits[0] - m);
    float e1 = nn_safe_exp_f32(logits[1] - m);
    float e2 = nn_safe_exp_f32(logits[2] - m);
    float s = e0 + e1 + e2;
    float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
    probs[0] = e0 * inv;
    probs[1] = e1 * inv;
    probs[2] = e2 * inv;
}

// Inicjalizuje strukturę modelu, przydziela jeden ciągły blok wag i ustawia wskaźniki na jego fragmenty.
bool nn_model_init(NN_Model* model, const NN_ModelConfig* cfg, NN_MemoryArena* arena, uint32_t seed) {
    if (!model || !cfg || !arena) return false;
    if (cfg->input_dim == 0u || cfg->hidden_dim == 0u) return false;

    memset(model, 0, sizeof(*model));
    model->cfg = *cfg;

    uint32_t in = cfg->input_dim;
    uint32_t h = cfg->hidden_dim;

    size_t sz_Wx = (size_t)h * in;
    size_t sz_Wh = (size_t)h * h;
    size_t sz_b = (size_t)h;
    size_t sz_decay = (size_t)h;
    size_t sz_head = (size_t)(in + h);
    size_t sz_b_s = 1u;
    size_t sz_grade_W = 3u * sz_head;
    size_t sz_grade_b = 3u;

    size_t total_floats = 0u;
    // Dla każdej bramki z, r, n mamy W (h*in), U (h*h) i bias b (h).
    total_floats += 3u * (sz_Wx + sz_Wh + sz_b);
    total_floats += sz_decay;
    total_floats += sz_head;
    total_floats += sz_b_s;
    total_floats += sz_grade_W;
    total_floats += sz_grade_b;

    model->weights_f32_count = total_floats;
    size_t blob_bytes = total_floats * sizeof(float);
    float* blob = (float*)nn_arena_alloc_aligned(arena, blob_bytes, 64u);
    if (!blob) return false;
    model->weights_blob = blob;

    float* p = blob;
    model->w.W_z = p; p += sz_Wx;
    model->w.U_z = p; p += sz_Wh;
    model->w.b_z = p; p += sz_b;

    model->w.W_r = p; p += sz_Wx;
    model->w.U_r = p; p += sz_Wh;
    model->w.b_r = p; p += sz_b;

    model->w.W_n = p; p += sz_Wx;
    model->w.U_n = p; p += sz_Wh;
    model->w.b_n = p; p += sz_b;

    model->w.w_decay = p; p += sz_decay;
    model->w.W_s = p; p += sz_head;
    model->w.b_s = p; p += sz_b_s;

    model->w.W_g = p; p += sz_grade_W;
    model->w.b_g = p; p += sz_grade_b;

    NN_XorShift32 rng;
    nn_xorshift32_seed(&rng, seed);

    float lim_Wx = nn__xavier_limit(in, h);
    float lim_Wh = nn__xavier_limit(h, h);
    float lim_head = nn__xavier_limit(in + h, 1u);
    float lim_grade = nn__xavier_limit(in + h, 3u);

    nn__init_uniform(model->w.W_z, sz_Wx, lim_Wx, &rng);
    nn__init_uniform(model->w.U_z, sz_Wh, lim_Wh, &rng);
    nn__init_zeros(model->w.b_z, sz_b);

    nn__init_uniform(model->w.W_r, sz_Wx, lim_Wx, &rng);
    nn__init_uniform(model->w.U_r, sz_Wh, lim_Wh, &rng);
    nn__init_zeros(model->w.b_r, sz_b);

    nn__init_uniform(model->w.W_n, sz_Wx, lim_Wx, &rng);
    nn__init_uniform(model->w.U_n, sz_Wh, lim_Wh, &rng);
    nn__init_zeros(model->w.b_n, sz_b);

    // Zanik czasu startuje od małych dodatnich wartości, żeby pamięć słabła, ale nie znikała od razu.
    for (uint32_t i = 0; i < h; ++i) {
        model->w.w_decay[i] = 0.01f + 0.02f * nn__rand_uniform_0_1(&rng);
    }

    nn__init_uniform(model->w.W_s, sz_head, lim_head, &rng);
    // Inicjalizacja b_s tak, by stability_s ≈ 20 dni na starcie. Bez tego stab=log(2)≈0.69
    // i przy typowym dt=30-100 dni recall_prob jest praktycznie zerem, co prowadzi
    // do gigantycznej pochodnej w glowie (-y/p z p=1e-7). 20 dni daje
    // recall_prob ≈ exp(-30/20) ≈ 0.22 — sensowny sygnal uczacy. Po fakcie i tak
    // stab dorasta do wartosci optymalnej dla danego rozkladu, ale start jest
    // numerycznie zdrowy.
    model->w.b_s[0] = 20.0f;

    nn__init_uniform(model->w.W_g, sz_grade_W, lim_grade, &rng);
    nn__init_zeros(model->w.b_g, sz_grade_b);

    return true;
}

// Wykonuje przejście w przód jednej sekwencji: historia aktualizuje stan GRU, a ostatni rekord jest celem predykcji.
void nn_model_forward_sequence(const NN_Model* model, const NN_CardSequence* seq, NN_ForwardResult* out) {
    if (!model || !seq || !seq->start || seq->length == 0u || !out) return;
    memset(out, 0, sizeof(*out));

    const uint32_t in = model->cfg.input_dim;
    const uint32_t h = model->cfg.hidden_dim;

    float x_buf[32];
    float h_prev[64];
    float h_star[64];
    float z[64];
    float r[64];
    float n_cand[64];

    uint32_t in_c = (in <= 32u) ? in : 32u;
    uint32_t h_c = (h <= 64u) ? h : 64u;

    for (uint32_t i = 0; i < h_c; ++i) h_prev[i] = 0.0f;

    // Spójnie z BPTT: przejście w przód iteruje TYLKO po historii (T-1 krokow).
    const uint32_t T = seq->length;
    const uint32_t T_hist = T - 1u;

    for (uint32_t t = 0; t < T_hist; ++t) {
        const NN_FSRSRecord* rec = &seq->start[t];
        float dt_step = (float)rec->elapsed_seconds / 86400.0f;

        nn_features_from_record(rec, t, x_buf, in_c);  // historia → pelne cechy

        if (dt_step == 0.0f) {
            for (uint32_t i = 0; i < h_c; ++i) h_star[i] = h_prev[i];
        } else {
            const float dt_norm = log1pf(dt_step);
            for (uint32_t i = 0; i < h_c; ++i) {
                float decay = nn_fast_exp_f32(-model->w.w_decay[i] * dt_norm);
                h_star[i] = h_prev[i] * decay;
            }
        }

        for (uint32_t i = 0; i < h_c; ++i) {
            z[i] = model->w.b_z[i];
            r[i] = model->w.b_r[i];
            n_cand[i] = model->w.b_n[i];
        }

        nn__matvec_acc_ld(model->w.W_z, h_c, in, in_c, x_buf, z);
        nn__matvec_acc_ld(model->w.U_z, h_c, h, h_c, h_star, z);
        nn__vec_sigmoid(z, h_c);

        nn__matvec_acc_ld(model->w.W_r, h_c, in, in_c, x_buf, r);
        nn__matvec_acc_ld(model->w.U_r, h_c, h, h_c, h_star, r);
        nn__vec_sigmoid(r, h_c);

        float rh[64];
        for (uint32_t i = 0; i < h_c; ++i) rh[i] = r[i] * h_star[i];
        nn__matvec_acc_ld(model->w.W_n, h_c, in, in_c, x_buf, n_cand);
        nn__matvec_acc_ld(model->w.U_n, h_c, h, h_c, rh, n_cand);
        nn__vec_tanh(n_cand, h_c);

        for (uint32_t i = 0; i < h_c; ++i) {
            float zi = z[i];
            h_prev[i] = (1.0f - zi) * n_cand[i] + zi * h_star[i];
        }

#if defined(_MSC_VER)
        if (t + 2u < T_hist) {
            _mm_prefetch((const char*)&seq->start[t + 2u], _MM_HINT_T0);
        }
#endif
    }

    // ===== GŁOWA WYJŚCIOWA =====
    const NN_FSRSRecord* last_rec = &seq->start[T - 1u];
    float last_dt_days = (float)last_rec->elapsed_seconds / 86400.0f;
    uint8_t last_rating = last_rec->rating;

    // Zanik przed głową: pamięć degraduje się w okresie dt[T-1] od ostatniej powtórki.
    float h_last_decayed[64];
    if (last_dt_days == 0.0f) {
        for (uint32_t i = 0; i < h_c; ++i) h_last_decayed[i] = h_prev[i];
    } else {
        const float dt_norm = log1pf(last_dt_days);
        for (uint32_t i = 0; i < h_c; ++i) {
            float decay = nn_fast_exp_f32(-model->w.w_decay[i] * dt_norm);
            h_last_decayed[i] = h_prev[i] * decay;
        }
    }

    // x_last MASKED — bez ratingu (target).
    nn_features_from_record_masked(last_rec, T - 1u, x_buf, in_c);

    float head_in[96];
    uint32_t head_n = in_c + h_c;
    for (uint32_t i = 0; i < in_c; ++i) head_in[i] = x_buf[i];
    for (uint32_t i = 0; i < h_c; ++i) head_in[in_c + i] = h_last_decayed[i];

    float s_raw = nn__dot(model->w.W_s, head_in, head_n) + model->w.b_s[0];

    float stability_s = nn__softplus(s_raw) + 1e-3f;

    // Prawdopodobieństwo pamiętania liczymy krzywą zapominania: im większe dt/S, tym mniejsza szansa pamiętania.
    // Bezpieczne expf — patrz nn_safe_exp_f32. Klamrujemy do [eps, 1-eps], by
    // entropia krzyzowa byla dobrze zdefiniowana niezaleznie od bledow numerycznych.
    float recall_prob = nn_safe_exp_f32(-(last_dt_days / stability_s));
    if (recall_prob < 1e-7f) recall_prob = 1e-7f;
    if (recall_prob > 1.0f - 1e-7f) recall_prob = 1.0f - 1e-7f;
    float loss = nn__recall_log_loss(recall_prob, last_rating);

    // Stratę oceny liczymy warunkowo tylko dla ratingów 2/3/4, bo rating 1 oznacza „zapomniałem”.
    float loss_grade = 0.0f;
    uint8_t predicted_rating = 1u;
    if (last_rating >= 2u) {
        uint32_t cls = (uint32_t)(last_rating - 2u);
        if (cls > 2u) cls = 2u;

        float logits[3];
        logits[0] = model->w.b_g[0];
        logits[1] = model->w.b_g[1];
        logits[2] = model->w.b_g[2];

        // W_g jest w układzie row-major [3 x (in + h)].
        for (uint32_t c = 0; c < 3u; ++c) {
            const float* row = model->w.W_g + (size_t)c * (size_t)(in + h);
            logits[c] += nn__dot(row, head_in, head_n);
        }

        float probs[3];
        nn__softmax3(logits, probs);
        uint32_t pred_cls = 0u;
        if (probs[1] > probs[pred_cls]) pred_cls = 1u;
        if (probs[2] > probs[pred_cls]) pred_cls = 2u;
        predicted_rating = (uint8_t)(pred_cls + 2u);

        float p = probs[cls];
        float eps = 1e-7f;
        if (p < eps) p = eps;
        loss_grade = -logf(p);
    }

    float lambda = model->cfg.loss_grade_lambda;
    float loss_total = loss + lambda * loss_grade;

    out->stability_s = stability_s;
    out->recall_prob = recall_prob;
    out->loss_recall = loss;
    out->loss_grade = loss_grade;
    out->loss_total = loss_total;
    out->predicted_rating = predicted_rating;
}