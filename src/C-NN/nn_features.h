#pragma once
/*
 * Plik: nn_features.h
 * Rola: publiczny interfejs inżynierii cech, czyli zamiany rekordu FSRS na wektor floatów dla sieci.
 */

#include <stdint.h>

#include "nn_data.h"

#ifdef __cplusplus
extern "C" {
#endif

    // Wspólna inżynieria cech dla pojedynczego rekordu FSRS-V2.
    //
    // Layout (input_dim = 14 to pełen wektor; mniejsze input_dim ucinają od końca):
    //   0       log1p(elapsed_days)          — gruba skala czasu
    //   1       log1p(elapsed_seconds)       — precyzyjna skala (sub-day)
    //   2..5    thermometer encoding rating (rating 1..4) — 4 bity narastające
    //   6..10   one-hot encoding state (0=new, 1=learning, 2=review, 3=relearning, 4=filtered)
    //   11      log1p(duration_ms / 1000)    — czas namyslu (sygnal trudnosci)
    //   12      log1p(step_index)            — "dojrzalosc" w sekwencji
    //   13      first_review_flag (1.0 jezeli to pierwsza powtorka, 0.0 inaczej)
    //
    // Suma: 14 cech.
    //
    // Wzbogacone cechy w stosunku do V1:
    //   + elapsed_seconds (precyzja sub-day, np. powtorki tego samego dnia)
    //   + duration_ms (krotkie czasy = pewne odp. "Easy", dlugie = "Hard"/"Again")
    //   + state w one-hot (zamiast normalized scalar — siec lepiej go wykorzysta)
    //   + first_review_flag (zaakcentowanie nowych kart vs powtorek)
    void nn_features_from_record(const NN_FSRSRecord* rec,
                                 uint32_t step_index,
                                 float* x,
                                 uint32_t input_dim);

    // Te same cechy, ale z wyzerowanymi informacjami znanymi dopiero po odpowiedzi użytkownika.
    //
    // KRYTYCZNE dla zapobiegania data leakage: cechy ostatniego rekordu (tego ktorego
    // rating chcemy przewidziec) NIE moga zawierac jego ratingu na wejsciu — inaczej
    // siec po prostu kopiuje target z input do output i osiaga 100% trafnosc bez
    // jakiegokolwiek uczenia. Zostaja tylko informacje znane przed kliknięciem:
    // czas od poprzedniej powtórki, numer powtórki i flaga pierwszej powtórki.
    void nn_features_from_record_masked(const NN_FSRSRecord* rec,
                                        uint32_t step_index,
                                        float* x,
                                        uint32_t input_dim);

#ifdef __cplusplus
}
#endif
