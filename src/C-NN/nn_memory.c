#define NOMINMAX
/*
 * Plik: nn_memory.c
 * Rola: implementacja areny pamięci oraz mapowania pliku danych przez Windows API.
 *
 * Arena ogranicza liczbę małych alokacji w pętli treningowej, a mmap pozwala czytać
 * duży plik danych bez kopiowania go do osobnej tablicy.
 */
#include "nn_memory.h"

#include <string.h>

#if defined(_WIN32)
#include <Windows.h>
#else
#error "This project currently implements memory mapping for Windows only."
#endif

// Sprawdza, czy alignment jest potęgą dwójki; jest to wymagane przez szybkie wyrównywanie bitowe.
static bool nn__is_power_of_two_size(size_t x) {
    return x != 0u && (x & (x - 1u)) == 0u;
}

// Tworzy arenę przez VirtualAlloc, czyli rezerwuje jeden duży blok pamięci procesu.
bool nn_arena_init(NN_MemoryArena* arena, size_t capacity_bytes) {
    if (!arena || capacity_bytes == 0u) return false;

    void* mem = VirtualAlloc(NULL, capacity_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!mem) return false;

    arena->base = (uint8_t*)mem;
    arena->capacity_bytes = capacity_bytes;
    arena->offset_bytes = 0u;
    return true;
}

// Zwalnia cały blok areny jednym wywołaniem VirtualFree.
void nn_arena_destroy(NN_MemoryArena* arena) {
    if (!arena) return;
    if (arena->base) {
        VirtualFree(arena->base, 0, MEM_RELEASE);
    }
    arena->base = NULL;
    arena->capacity_bytes = 0u;
    arena->offset_bytes = 0u;
}

// Czyści arenę logicznie przez cofnięcie offsetu; stare dane zostają nadpisane przez kolejne alokacje.
void nn_arena_reset(NN_MemoryArena* arena) {
    if (!arena) return;
    arena->offset_bytes = 0u;
}

// Alokuje pamięć z areny, wyrównując początek bloku np. do 64 bajtów dla cache/SIMD.
void* nn_arena_alloc_aligned(NN_MemoryArena* arena, size_t size_bytes, size_t alignment) {
    if (!arena || !arena->base || size_bytes == 0u) return NULL;
    if (!nn__is_power_of_two_size(alignment)) return NULL;

    size_t aligned = nn_align_up_size(arena->offset_bytes, alignment);
    if (aligned > arena->capacity_bytes) return NULL;
    if (size_bytes > arena->capacity_bytes - aligned) return NULL;

    void* ptr = arena->base + aligned;
    arena->offset_bytes = aligned + size_bytes;
    return ptr;
}

// Zamienia rozmiar pliku z uint64_t na size_t, wykrywając przepełnienie na platformach 32-bit.
static size_t nn__file_size_u64_to_size(uint64_t v) {
    if (v > (uint64_t)(~(size_t)0)) return 0u;
    return (size_t)v;
}

// Otwiera plik i tworzy widok pamięci tylko do odczytu; system operacyjny ładuje strony na żądanie.
bool nn_mapped_file_open_wide(const wchar_t* path, NN_MappedFile* out_file) {
    if (!path || !out_file) return false;
    memset(out_file, 0, sizeof(*out_file));

    HANDLE hFile = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hFile == INVALID_HANDLE_VALUE) return false;

    LARGE_INTEGER size;
    if (!GetFileSizeEx(hFile, &size)) {
        CloseHandle(hFile);
        return false;
    }

    if (size.QuadPart <= 0) {
        CloseHandle(hFile);
        return false;
    }

    HANDLE hMap = CreateFileMappingW(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hMap) {
        CloseHandle(hFile);
        return false;
    }

    const uint8_t* data = (const uint8_t*)MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    if (!data) {
        CloseHandle(hMap);
        CloseHandle(hFile);
        return false;
    }

    size_t sz = nn__file_size_u64_to_size((uint64_t)size.QuadPart);
    if (sz == 0u) {
        UnmapViewOfFile(data);
        CloseHandle(hMap);
        CloseHandle(hFile);
        return false;
    }

    out_file->file_handle = (void*)hFile;
    out_file->mapping_handle = (void*)hMap;
    out_file->data = data;
    out_file->size_bytes = sz;
    return true;
}

// Zamyka zmapowany plik w odwrotnej kolejności: widok, mapping, uchwyt pliku.
void nn_mapped_file_close(NN_MappedFile* file) {
    if (!file) return;

    if (file->data) {
        UnmapViewOfFile(file->data);
    }
    if (file->mapping_handle) {
        CloseHandle((HANDLE)file->mapping_handle);
    }
    if (file->file_handle) {
        CloseHandle((HANDLE)file->file_handle);
    }

    file->file_handle = NULL;
    file->mapping_handle = NULL;
    file->data = NULL;
    file->size_bytes = 0u;
}
