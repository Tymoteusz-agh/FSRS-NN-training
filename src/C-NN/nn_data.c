/*
 * Plik: nn_data.c
 * Rola: przechodzenie po zmapowanych rekordach `neuro_fsrs_data.bin` bez kopiowania danych.
 *
 * Rekordy są posortowane według karty i czasu, więc cała historia jednej karty leży
 * obok siebie w pamięci. Dzięki temu zwykły liniowy skan szybko zwraca kolejne sekwencje.
 */

#include "nn_data.h"

// Odczytuje następną pełną sekwencję jednej karty, zaczynając od pozycji `*in_out_pos`.
bool nn_data_next_sequence(const NN_DataView* view, size_t* in_out_pos, NN_CardSequence* out_seq) {
    if (!view || !view->records || !in_out_pos || !out_seq) return false;
    size_t pos = *in_out_pos;
    if (pos >= view->record_count) return false;

    const NN_FSRSRecord* start = &view->records[pos];
    uint32_t cid = start->card_idx;

    size_t end = pos + 1u;
    while (end < view->record_count && view->records[end].card_idx == cid) {
        ++end;
    }

    out_seq->start = start;
    out_seq->card_idx = cid;
    out_seq->length = (uint32_t)(end - pos);

    *in_out_pos = end;
    return true;
}
