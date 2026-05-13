#pragma once
/*
 * Plik: nn_data.h
 * Rola: opis binarnego formatu danych FSRS oraz struktur widoku na rekordy i sekwencje kart.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

	// Format binarny V2 — generowany przez csv_to_bin.exe z danych FSRS-Anki-20k.
	// Każdy rekord ma dokładnie 16 bajtów (4 rekordy mieszczą się w jednej linii cache 64B):
	// - uint32_t card_idx        (globally unique)
	// - uint16_t elapsed_days    (-1 → 0)
	// - uint8_t  rating          (1..4)
	// - uint8_t  state           (0..4: 0=new, 1=learning, 2=review, 3=relearning, 4=filtered)
	// - uint32_t elapsed_seconds (-1 → 0; bardziej precyzyjne niz days)
	// - uint32_t duration_ms     (czas trwania powtorki — sygnal trudnosci)

#if defined(_MSC_VER)
#pragma pack(push, 1)
#define NN__PACKED
#else
#define NN__PACKED __attribute__((packed))
#endif
	typedef struct NN__PACKED NN_FSRSRecord {
		uint32_t card_idx;
		uint16_t elapsed_days;
		uint8_t rating;
		uint8_t state;
		uint32_t elapsed_seconds;
		uint32_t duration_ms;
	} NN_FSRSRecord;
#if defined(_MSC_VER)
#pragma pack(pop)
#endif
#undef NN__PACKED

	typedef char NN__static_assert_record_size[(sizeof(NN_FSRSRecord) == 16) ? 1 : -1];

	// Widok na cały zmapowany plik danych jako tablicę rekordów.
	typedef struct NN_DataView {
		const NN_FSRSRecord* records;
		size_t record_count;
	} NN_DataView;

	// Ciąg rekordów należących do jednej karty; rekordy są ułożone rosnąco po czasie.
	typedef struct NN_CardSequence {
		const NN_FSRSRecord* start;
		uint32_t card_idx;
		uint32_t length;
	} NN_CardSequence;

	// Zwraca następną sekwencję karty i przesuwa pozycję wejściową za tę sekwencję.
	bool nn_data_next_sequence(const NN_DataView* view, size_t* in_out_pos, NN_CardSequence* out_seq);

#ifdef __cplusplus
}
#endif
