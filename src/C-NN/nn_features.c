#include "nn_features.h"
/*
 * Plik: nn_features.c
 * Rola: implementacja inżynierii cech dla rekordów FSRS-V2.
 *
 * Funkcje tworzą wektor wejściowy sieci. Część cech jest logarytmowana, żeby bardzo
 * duże wartości czasu nie dominowały nad ratingiem, stanem i numerem powtórki.
 */

#include <math.h>

// Zamienia pojedynczy rekord FSRS na pełny wektor cech wejściowych.
void nn_features_from_record(const NN_FSRSRecord* rec,
                             uint32_t step_index,
                             float* x,
                             uint32_t input_dim) {
    if (!x || input_dim == 0u || !rec) return;

    for (uint32_t i = 0; i < input_dim; ++i) x[i] = 0.0f;

    // 0: log1p(elapsed_days). Skala dni (do 65535) kompresowana do ~11.
    if (input_dim >= 1) {
        x[0] = log1pf((float)rec->elapsed_days);
    }

    // 1: log1p(elapsed_seconds). Sub-day precyzja: "5 minut temu" vs "3 godz. temu".
    // log1p(86400) ≈ 11.4 → 1 dzień; log1p(60) ≈ 4.1 → 1 minuta. Niesymetryczna
    // ale informatywna skala.
    if (input_dim >= 2) {
        x[1] = log1pf((float)rec->elapsed_seconds);
    }

    // 2..5: thermometer rating (1..4 → narastajace bity).
    if (input_dim >= 6) {
        uint32_t r = rec->rating;
        if (r > 4u) r = 4u;
        for (uint32_t k = 0; k < 4u; ++k) {
            x[2u + k] = (k < r) ? 1.0f : 0.0f;
        }
    }

    // 6..10: one-hot state (0=new, 1=learning, 2=review, 3=relearning, 4=filtered).
    // One-hot zamiast scalar — pozwala sieci nauczyc sie kazdego stanu osobno
    // (state to nieuporzadkowana kategoria, scalar by sztucznie nadawal porzadek).
    if (input_dim >= 11) {
        uint32_t s = rec->state;
        if (s > 4u) s = 4u;
        x[6u + s] = 1.0f;
    }

    // 11: log1p(duration_seconds). Duration ms / 1000 — sygnal trudnosci.
    // Krotkie odpowiedzi (<2s) = pewne i latwe; dlugie (>10s) = trudne lub Again.
    if (input_dim >= 12) {
        float dur_s = (float)rec->duration_ms / 1000.0f;
        x[11] = log1pf(dur_s);
    }

    // 12: log1p(step_index) — "dojrzalosc" karty.
    if (input_dim >= 13) {
        x[12] = log1pf((float)step_index);
    }

    // 13: first_review_flag (1 dla pierwszej powtorki, 0 dla pozniejszych).
    // Faza akwizycji vs faza retencji — siec moze sie inaczej zachowac.
    if (input_dim >= 14) {
        x[13] = (step_index == 0u) ? 1.0f : 0.0f;
    }
}

// Tworzy cechy dla rekordu, którego rating dopiero przewidujemy, więc usuwa informacje znane po kliknięciu.
void nn_features_from_record_masked(const NN_FSRSRecord* rec,
                                    uint32_t step_index,
                                    float* x,
                                    uint32_t input_dim) {
    nn_features_from_record(rec, step_index, x, input_dim);
    // Zerujemy WSZYSTKO co znamy dopiero PO klikniecie uzytkownika:
    //  - rating (x[2..5]) — to jest wlasnie target predykcji.
    //  - state (x[6..10]) — state moze zmienic sie WSKUTEK klikniecia.
    //  - duration_ms (x[11]) — czas namyslu znany dopiero PO odpowiedzi.
    // Zostaja: elapsed_days/seconds, step_index, first_review_flag — to wszystko
    // wartosci znane PRZED klikniem (czas od ostatniej powtorki, numer powtorki).
    if (input_dim >= 6) {
        x[2] = x[3] = x[4] = x[5] = 0.0f;
    }
    if (input_dim >= 11) {
        x[6] = x[7] = x[8] = x[9] = x[10] = 0.0f;
    }
    if (input_dim >= 12) {
        x[11] = 0.0f;
    }
}
