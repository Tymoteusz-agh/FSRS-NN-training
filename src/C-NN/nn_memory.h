#pragma once
/*
 * Plik: nn_memory.h
 * Rola: interfejs niskopoziomowej pamięci projektu: arena alokacji oraz mapowanie pliku danych.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <wchar.h>

#ifdef __cplusplus
extern "C" {
#endif

	// Implementacja dla Windows:
	// - mapowanie pliku: CreateFileW / CreateFileMappingW / MapViewOfFile,
	// - arena: VirtualAlloc + prosty alokator przesuwający offset.

	// Arena pamięci: duży blok, z którego kolejne alokacje są wydawane przez przesuwanie offsetu.
	typedef struct NN_MemoryArena {
		uint8_t* base;
		size_t capacity_bytes;
		size_t offset_bytes;
	} NN_MemoryArena;

	// Rezerwuje i zatwierdza blok pamięci dla areny.
	bool nn_arena_init(NN_MemoryArena* arena, size_t capacity_bytes);
	// Zwalnia cały blok pamięci areny.
	void nn_arena_destroy(NN_MemoryArena* arena);
	// Zeruje offset, dzięki czemu można ponownie wykorzystać pamięć scratch bez wielu free().
	void nn_arena_reset(NN_MemoryArena* arena);
	// Alokuje wyrównany fragment pamięci z areny.
	void* nn_arena_alloc_aligned(NN_MemoryArena* arena, size_t size_bytes, size_t alignment);

	// Uchwyt zmapowanego pliku: dane są czytane bez kopiowania całego pliku do osobnego bufora.
	typedef struct NN_MappedFile {
		void* file_handle;
		void* mapping_handle;
		const uint8_t* data;
		size_t size_bytes;
	} NN_MappedFile;

	// Otwiera plik wide-string i mapuje go do pamięci tylko do odczytu.
	bool nn_mapped_file_open_wide(const wchar_t* path, NN_MappedFile* out_file);
	// Odmapowuje widok pliku i zamyka uchwyty Windows.
	void nn_mapped_file_close(NN_MappedFile* file);

	// Wyrównuje wartość w górę do najbliższej wielokrotności alignment; alignment musi być potęgą dwójki.
	static inline size_t nn_align_up_size(size_t value, size_t alignment) {
		return (value + (alignment - 1u)) & ~(alignment - 1u);
	}

#ifdef __cplusplus
}
#endif