#include "nn_bptt.h"
/*
 * Plik: nn_bptt.c
 * Rola: ręczne liczenie gradientów TA-GRU metodą Backpropagation Through Time.
 *
 * Ten moduł jest najważniejszą częścią uczenia: najpierw wykonuje forward pass i
 * zapamiętuje stany pośrednie, a potem idzie od końca sekwencji do początku i wpisuje
 * pochodne do bufora gradientów odpowiadającego ciągłemu blokowi wag modelu.
 */

#include "nn_features.h"
#include "nn_math.h"

#include <math.h>
#include <string.h>

// ===== Cel architektoniczny =====
//
// Sekwencja zawiera T rekordow karty: rec[0..T-2] to HISTORIA powtorek,
// rec[T-1] to powtorka ktorej rating chcemy przewidziec.
//
// Przejście w przód przez GRU iteruje TYLKO po historii (T-1 krokow). Stan ukryty h_last
// po historii reprezentuje "co siec wie o tej karcie do tej pory". Nastepnie
// stosujemy decay tego stanu o dt[T-1] (czas od ostatniej powtorki — pamiec sie
// degraduje), uzyskujac h_last_decayed. Glowa modelu liczy predykcje z
// [x_last_masked; h_last_decayed], gdzie x_last_masked to cechy rec[T-1] z
// WYZEROWANYM rating (bo to wlasnie target).
//
// Wczesniejsza wersja byla błędna: przejście w przód iterowalo po wszystkich T rekordach
// wlacznie z rec[T-1], ktorego cechy zawieraly thermometer-encoded rating.
// Siec dostawala swoja odpowiedz na wejscie i kopiowala ja → 100% grade_acc bez uczenia.

// ===== Class weights (anti-niezbalansowanie) =====
//
// Wagi sa skalibrowane lagodnie — silniejsze wagi (3.0/2.5) sprawialy ze gradient
// uciekal od rzeczywistej dystrybucji testowej (65% Good) i model osiagal lokalne
// optimum dla "balanced" treningu, ale slabo generalizowal do testu.
//
// Aktualne wartosci to kompromis: lekko podbijamy rzadkie klasy, ale pozostajemy
// blisko realnej dystrybucji.
#define NN_BPTT_W_RECALL_NEG  2.0f   // y = 0 (zapomnial, 2% danych) — bylo 3.0
#define NN_BPTT_W_RECALL_POS  1.0f   // y = 1 (pamietal, 98% danych)
#define NN_BPTT_W_GRADE_HARD  1.5f   // cls = 0 (rating = 2, 13%) — bylo 2.5
#define NN_BPTT_W_GRADE_GOOD  1.0f   // cls = 1 (rating = 3, 71%)
#define NN_BPTT_W_GRADE_EASY  1.5f   // cls = 2 (rating = 4, 14%) — bylo 2.5

// ---------- Lokalne pomocniki ----------

// Liczy binarny log-loss pamiętania dla jednej predykcji.
static float nn__bptt_recall_log_loss(float p, uint8_t rating) {
    float y = (rating >= 2u) ? 1.0f : 0.0f;
    const float eps = 1e-7f;
    if (p < eps) p = eps;
    if (p > 1.0f - eps) p = 1.0f - eps;
    return -(y * logf(p) + (1.0f - y) * logf(1.0f - p));
}

// Stabilny softmax dla trzech klas ocen, używany w głowie oceny.
static void nn__bptt_softmax3(const float logits[3], float probs[3]) {
    float m = logits[0];
    if (logits[1] > m) m = logits[1];
    if (logits[2] > m) m = logits[2];
    float e0 = nn_safe_exp_f32(logits[0] - m);
    float e1 = nn_safe_exp_f32(logits[1] - m);
    float e2 = nn_safe_exp_f32(logits[2] - m);
    float s = e0 + e1 + e2;
    float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
    probs[0] = e0 * inv;
    probs[1] = e1 * inv;
    probs[2] = e2 * inv;
}

// ---------- BPTT pojedynczej sekwencji ----------

// Liczy stratę i gradienty dla jednej karty; wynik trafia do grads_blob w tym samym układzie co weights_blob.
void nn_bptt_sequence(const NN_Model* model,
    const NN_CardSequence* seq,
    float* grads_blob,
    NN_MemoryArena* scratch_arena,
    float* out_loss_total) {
    const uint32_t in = model->cfg.input_dim;
    const uint32_t h = model->cfg.hidden_dim;

    if (in > 32u || h > 64u) {
        if (out_loss_total) *out_loss_total = 0.0f;
        return;
    }

    const uint32_t T = seq->length;
    if (T == 0u) {
        if (out_loss_total) *out_loss_total = 0.0f;
        return;
    }
    const uint32_t T_hist = T - 1u;  // krokow GRU (historia bez ostatniego rekordu)

    const float* w0 = (const float*)model->weights_blob;
    float* g0 = grads_blob;

    // H zawsze alokowane na (T_hist + 1) wektorow (przynajmniej 1 — dla h_init).
    float* H = (float*)nn_arena_alloc_aligned(scratch_arena, (size_t)(T_hist + 1u) * h * sizeof(float), 64u);
    if (!H) {
        if (out_loss_total) *out_loss_total = 0.0f;
        return;
    }
    memset(H, 0, (size_t)(T_hist + 1u) * h * sizeof(float));

    // Bufory dla krokow GRU — alokowane tylko gdy T_hist > 0.
    float* X = NULL;
    float* Hs = NULL;
    float* Z = NULL;
    float* R = NULL;
    float* N = NULL;
    float* RH = NULL;

    if (T_hist > 0u) {
        X = (float*)nn_arena_alloc_aligned(scratch_arena, (size_t)T_hist * in * sizeof(float), 64u);
        Hs = (float*)nn_arena_alloc_aligned(scratch_arena, (size_t)T_hist * h * sizeof(float), 64u);
        Z = (float*)nn_arena_alloc_aligned(scratch_arena, (size_t)T_hist * h * sizeof(float), 64u);
        R = (float*)nn_arena_alloc_aligned(scratch_arena, (size_t)T_hist * h * sizeof(float), 64u);
        N = (float*)nn_arena_alloc_aligned(scratch_arena, (size_t)T_hist * h * sizeof(float), 64u);
        RH = (float*)nn_arena_alloc_aligned(scratch_arena, (size_t)T_hist * h * sizeof(float), 64u);
        if (!X || !Hs || !Z || !R || !N || !RH) {
            if (out_loss_total) *out_loss_total = 0.0f;
            return;
        }
    }

    // ===== FORWARD: GRU przez historię (rekordy 0..T-2) =====
    for (uint32_t t = 0; t < T_hist; ++t) {
        const NN_FSRSRecord* rec = &seq->start[t];
        // dt w days z precyzja sub-day z elapsed_seconds (FSRS-V2: powtorki tego samego
        // dnia maja dt rzedu godzin/sekund, nie 0).
        float dt_step = (float)rec->elapsed_seconds / 86400.0f;

        float* x_t = X + (size_t)t * in;
        nn_features_from_record(rec, t, x_t, in);  // historia → pelne cechy z rating

        const float* h_prev = H + (size_t)t * h;
        float* h_star = Hs + (size_t)t * h;

        if (dt_step == 0.0f) {
            for (uint32_t i = 0; i < h; ++i) {
                h_star[i] = h_prev[i];
            }
        } else {
            const float dt_norm = log1pf(dt_step);
            for (uint32_t i = 0; i < h; ++i) {
                float decay = nn_fast_exp_f32(-model->w.w_decay[i] * dt_norm);
                h_star[i] = h_prev[i] * decay;
            }
        }

        float* z = Z + (size_t)t * h;
        float* r = R + (size_t)t * h;
        float* n = N + (size_t)t * h;

        for (uint32_t i = 0; i < h; ++i) {
            z[i] = model->w.b_z[i];
            r[i] = model->w.b_r[i];
            n[i] = model->w.b_n[i];
        }

        for (uint32_t i = 0; i < h; ++i) {
            const float* rowWz = model->w.W_z + (size_t)i * in;
            const float* rowWr = model->w.W_r + (size_t)i * in;
            const float* rowWn = model->w.W_n + (size_t)i * in;
            float sumz = z[i];
            float sumr = r[i];
            float sumn = n[i];
            for (uint32_t j = 0; j < in; ++j) {
                float xj = x_t[j];
                sumz += rowWz[j] * xj;
                sumr += rowWr[j] * xj;
                sumn += rowWn[j] * xj;
            }
            z[i] = sumz;
            r[i] = sumr;
            n[i] = sumn;
        }

        for (uint32_t i = 0; i < h; ++i) {
            const float* rowUz = model->w.U_z + (size_t)i * h;
            const float* rowUr = model->w.U_r + (size_t)i * h;
            float sumz = z[i];
            float sumr = r[i];
            for (uint32_t j = 0; j < h; ++j) {
                float hs = h_star[j];
                sumz += rowUz[j] * hs;
                sumr += rowUr[j] * hs;
            }
            z[i] = nn_fast_sigmoid_f32(sumz);
            r[i] = nn_fast_sigmoid_f32(sumr);
        }

        float* rh = RH + (size_t)t * h;
        for (uint32_t i = 0; i < h; ++i) rh[i] = r[i] * h_star[i];

        for (uint32_t i = 0; i < h; ++i) {
            const float* rowUn = model->w.U_n + (size_t)i * h;
            float sumn = n[i];
            for (uint32_t j = 0; j < h; ++j) {
                sumn += rowUn[j] * rh[j];
            }
            n[i] = nn_fast_tanh_f32(sumn);
        }

        float* h_cur = H + (size_t)(t + 1u) * h;
        for (uint32_t i = 0; i < h; ++i) {
            float zi = z[i];
            h_cur[i] = (1.0f - zi) * n[i] + zi * h_star[i];
        }

    }

    // ===== HEAD: rec[T-1] =====
    const NN_FSRSRecord* last_rec = &seq->start[T - 1u];
    // Precyzja krótsza niż dzień — patrz komentarz w pętli przejścia w przód.
    float last_dt_days = (float)last_rec->elapsed_seconds / 86400.0f;
    uint8_t last_rating = last_rec->rating;

    // h_last = stan po historii (= 0 gdy T_hist == 0).
    const float* h_last = H + (size_t)T_hist * h;

    // Zanik czasu przed głową: pamięć degraduje się w okresie dt[T-1] od ostatniej powtórki.
    float h_last_decayed[64];
    float head_decay[64];          // zachowujemy do BPTT
    if (last_dt_days == 0.0f) {
        for (uint32_t i = 0; i < h; ++i) {
            h_last_decayed[i] = h_last[i];
            head_decay[i] = 1.0f;
        }
    } else {
        const float dt_norm = log1pf(last_dt_days);
        for (uint32_t i = 0; i < h; ++i) {
            float decay = nn_fast_exp_f32(-model->w.w_decay[i] * dt_norm);
            head_decay[i] = decay;
            h_last_decayed[i] = h_last[i] * decay;
        }
    }

    // x_last MASKED — bez ratingu, bo to target.
    float x_last_masked[32];
    nn_features_from_record_masked(last_rec, T - 1u, x_last_masked, in);

    float head_in[96];
    const uint32_t head_n = in + h;
    for (uint32_t i = 0; i < in; ++i) head_in[i] = x_last_masked[i];
    for (uint32_t i = 0; i < h; ++i) head_in[in + i] = h_last_decayed[i];

    // Stabilność z głowy modelu. Softplus wymusza dodatnią wartość S.
    float s_raw = 0.0f;
    for (uint32_t i = 0; i < head_n; ++i) s_raw += model->w.W_s[i] * head_in[i];
    s_raw += model->w.b_s[0];

    float stability_s;
    float ds_dsraw;
    if (s_raw > 20.0f) {
        stability_s = s_raw + 1e-3f;
        ds_dsraw = 1.0f;
    } else {
        float ex = nn_safe_exp_f32(s_raw);
        stability_s = logf(1.0f + ex) + 1e-3f;
        ds_dsraw = nn_fast_sigmoid_f32(s_raw);
    }

    float recall_prob_raw = nn_safe_exp_f32(-(last_dt_days / stability_s));
    float loss_recall = nn__bptt_recall_log_loss(recall_prob_raw, last_rating);

    float loss_grade = 0.0f;
    float d_head[96];
    for (uint32_t i = 0; i < head_n; ++i) d_head[i] = 0.0f;

    float y = (last_rating >= 2u) ? 1.0f : 0.0f;
    const float eps = 1e-7f;
    float p = recall_prob_raw;
    if (p < eps) p = eps;
    if (p > 1.0f - eps) p = 1.0f - eps;
    float recall_prob = p;

    // Wagujemy WYŁĄCZNIE gradient — raportowana strata pozostaje "uczciwa" i porównywalna z punktem odniesienia.
    float w_recall = (y > 0.5f) ? NN_BPTT_W_RECALL_POS : NN_BPTT_W_RECALL_NEG;
    float dL_dp = w_recall * (-(y / p) + ((1.0f - y) / (1.0f - p)));
    float dp_ds = recall_prob * (last_dt_days / (stability_s * stability_s));
    float dL_ds = dL_dp * dp_ds;
    float dL_dsraw = dL_ds * ds_dsraw;

    // Gradient W_s, b_s, propagacja do head_in (czyli x_last_masked + h_last_decayed).
    float* gW_s = g0 + (model->w.W_s - w0);
    float* gb_s = g0 + (model->w.b_s - w0);
    for (uint32_t i = 0; i < head_n; ++i) {
        gW_s[i] += dL_dsraw * head_in[i];
        d_head[i] += dL_dsraw * model->w.W_s[i];
    }
    gb_s[0] += dL_dsraw;

    // Głowa oceny: softmax3 + entropia krzyżowa dla klas Hard/Good/Easy.
    if (last_rating >= 2u) {
        uint32_t cls = (uint32_t)(last_rating - 2u);
        if (cls > 2u) cls = 2u;

        float logits[3];
        logits[0] = model->w.b_g[0];
        logits[1] = model->w.b_g[1];
        logits[2] = model->w.b_g[2];

        const uint32_t ld = head_n;
        for (uint32_t c = 0; c < 3u; ++c) {
            const float* row = model->w.W_g + (size_t)c * ld;
            for (uint32_t i = 0; i < head_n; ++i) logits[c] += row[i] * head_in[i];
        }

        float probs[3];
        nn__bptt_softmax3(logits, probs);

        float pc = probs[cls];
        if (pc < eps) pc = eps;
        loss_grade = -logf(pc);

        // Wagujemy WYŁĄCZNIE gradient — raportowana strata pozostaje porównywalna z punktem odniesienia.
        float w_grade;
        switch (cls) {
            case 0u:  w_grade = NN_BPTT_W_GRADE_HARD; break;
            case 1u:  w_grade = NN_BPTT_W_GRADE_GOOD; break;
            default:  w_grade = NN_BPTT_W_GRADE_EASY; break;
        }

        float dlogits[3];
        dlogits[0] = probs[0];
        dlogits[1] = probs[1];
        dlogits[2] = probs[2];
        dlogits[cls] -= 1.0f;

        float scale = model->cfg.loss_grade_lambda * w_grade;
        dlogits[0] *= scale;
        dlogits[1] *= scale;
        dlogits[2] *= scale;

        float* gW_g = g0 + (model->w.W_g - w0);
        float* gb_g = g0 + (model->w.b_g - w0);

        for (uint32_t c = 0; c < 3u; ++c) {
            gb_g[c] += dlogits[c];
            const float* rowW = model->w.W_g + (size_t)c * ld;
            float* rowG = gW_g + (size_t)c * ld;
            for (uint32_t i = 0; i < head_n; ++i) {
                rowG[i] += dlogits[c] * head_in[i];
                d_head[i] += dlogits[c] * rowW[i];
            }
        }
    }

    float loss_total = loss_recall + model->cfg.loss_grade_lambda * loss_grade;
    if (out_loss_total) *out_loss_total = loss_total;

    // ===== BACKWARD =====

    // d_head[0..in-1] dotyczy x_last_masked — DEAD END (cechy nie maja nigdzie isc).
    // d_head[in..head_n-1] dotyczy h_last_decayed — propaguje przez krok zaniku do h_last.

    // Krok 1: propagacja wstecz przez zanik przed głową (h_last_decayed = h_last * head_decay).
    float dh_next[64];
    float* gw_decay = g0 + (model->w.w_decay - w0);
    if (last_dt_days == 0.0f) {
        for (uint32_t i = 0; i < h; ++i) {
            dh_next[i] = d_head[in + i];
        }
    } else {
        const float dt_norm = log1pf(last_dt_days);
        for (uint32_t i = 0; i < h; ++i) {
            float dh_dec = d_head[in + i];
            float decay = head_decay[i];
            dh_next[i] = dh_dec * decay;
            float contrib = dh_dec * (-dt_norm) * (h_last[i] * decay);
            gw_decay[i] += contrib;
        }
    }

    // Krok 2: BPTT przez T_hist krokow GRU. Dla T_hist=0 (T=1) pomijamy.
    for (int32_t ti = (int32_t)T_hist - 1; ti >= 0; --ti) {
        const uint32_t t = (uint32_t)ti;
        const float* x_t = X + (size_t)t * in;
        const float* h_prev = H + (size_t)t * h;
        const float* h_star = Hs + (size_t)t * h;
        const float* z = Z + (size_t)t * h;
        const float* r = R + (size_t)t * h;
        const float* n = N + (size_t)t * h;
        const float* rh = RH + (size_t)t * h;

        float dh[64];
        for (uint32_t i = 0; i < h; ++i) dh[i] = dh_next[i];

        // dx_local nie jest już zasilany od strony głowy: x_last to wejście głowy, nie krok GRU.
        float dx_local[32];
        for (uint32_t i = 0; i < in; ++i) dx_local[i] = 0.0f;

        // h = (1-z)*n + z*h_star
        float dn[64];
        float dz[64];
        float dh_star_acc[64];
        for (uint32_t i = 0; i < h; ++i) {
            dn[i] = dh[i] * (1.0f - z[i]);
            dz[i] = dh[i] * (h_star[i] - n[i]);
            dh_star_acc[i] = dh[i] * z[i];
        }

        float da_n[64];
        for (uint32_t i = 0; i < h; ++i) {
            float tn = n[i];
            da_n[i] = dn[i] * (1.0f - tn * tn);
        }

        float* gW_n = g0 + (model->w.W_n - w0);
        float* gU_n = g0 + (model->w.U_n - w0);
        float* gb_n = g0 + (model->w.b_n - w0);

        for (uint32_t i = 0; i < h; ++i) {
            gb_n[i] += da_n[i];
            float* rowGW = gW_n + (size_t)i * in;
            const float* rowW = model->w.W_n + (size_t)i * in;
            for (uint32_t j = 0; j < in; ++j) {
                rowGW[j] += da_n[i] * x_t[j];
                dx_local[j] += da_n[i] * rowW[j];
            }
            float* rowGU = gU_n + (size_t)i * h;
            for (uint32_t j = 0; j < h; ++j) {
                rowGU[j] += da_n[i] * rh[j];
            }
        }

        float d_rh[64];
        for (uint32_t j = 0; j < h; ++j) {
            float s = 0.0f;
            for (uint32_t i = 0; i < h; ++i) {
                s += model->w.U_n[(size_t)i * h + j] * da_n[i];
            }
            d_rh[j] = s;
        }

        float dr[64];
        for (uint32_t i = 0; i < h; ++i) {
            dr[i] = d_rh[i] * h_star[i];
            dh_star_acc[i] += d_rh[i] * r[i];
        }

        float da_r[64];
        for (uint32_t i = 0; i < h; ++i) {
            float ri = r[i];
            da_r[i] = dr[i] * ri * (1.0f - ri);
        }

        float* gW_r = g0 + (model->w.W_r - w0);
        float* gU_r = g0 + (model->w.U_r - w0);
        float* gb_r = g0 + (model->w.b_r - w0);

        for (uint32_t i = 0; i < h; ++i) {
            gb_r[i] += da_r[i];
            float* rowGW = gW_r + (size_t)i * in;
            const float* rowW = model->w.W_r + (size_t)i * in;
            for (uint32_t j = 0; j < in; ++j) {
                rowGW[j] += da_r[i] * x_t[j];
                dx_local[j] += da_r[i] * rowW[j];
            }
            float* rowGU = gU_r + (size_t)i * h;
            for (uint32_t j = 0; j < h; ++j) {
                rowGU[j] += da_r[i] * h_star[j];
            }
        }

        for (uint32_t j = 0; j < h; ++j) {
            float s = 0.0f;
            for (uint32_t i = 0; i < h; ++i) {
                s += model->w.U_r[(size_t)i * h + j] * da_r[i];
            }
            dh_star_acc[j] += s;
        }

        float da_z[64];
        for (uint32_t i = 0; i < h; ++i) {
            float zi = z[i];
            da_z[i] = dz[i] * zi * (1.0f - zi);
        }

        float* gW_z = g0 + (model->w.W_z - w0);
        float* gU_z = g0 + (model->w.U_z - w0);
        float* gb_z = g0 + (model->w.b_z - w0);

        for (uint32_t i = 0; i < h; ++i) {
            gb_z[i] += da_z[i];
            float* rowGW = gW_z + (size_t)i * in;
            const float* rowW = model->w.W_z + (size_t)i * in;
            for (uint32_t j = 0; j < in; ++j) {
                rowGW[j] += da_z[i] * x_t[j];
                dx_local[j] += da_z[i] * rowW[j];
            }
            float* rowGU = gU_z + (size_t)i * h;
            for (uint32_t j = 0; j < h; ++j) {
                rowGU[j] += da_z[i] * h_star[j];
            }
        }

        for (uint32_t j = 0; j < h; ++j) {
            float s = 0.0f;
            for (uint32_t i = 0; i < h; ++i) {
                s += model->w.U_z[(size_t)i * h + j] * da_z[i];
            }
            dh_star_acc[j] += s;
        }

        // Backprop przez zanik czasu w kroku t.
        float dh_prev_next[64];
        const float dt_raw = (float)seq->start[t].elapsed_seconds / 86400.0f;
        const float dt_norm = log1pf(dt_raw);
        if (dt_raw == 0.0f) {
            for (uint32_t i = 0; i < h; ++i) {
                dh_prev_next[i] = dh_star_acc[i];
            }
        } else {
            for (uint32_t i = 0; i < h; ++i) {
                float decay = nn_fast_exp_f32(-model->w.w_decay[i] * dt_norm);
                dh_prev_next[i] = dh_star_acc[i] * decay;
                float contrib = dh_star_acc[i] * (-dt_norm) * (h_prev[i] * decay);
                gw_decay[i] += contrib;
            }
        }

        for (uint32_t i = 0; i < h; ++i) dh_next[i] = dh_prev_next[i];
    }
}
