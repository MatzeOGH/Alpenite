#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include <glm/glm.hpp>
#include <zpp_bits.h>

namespace alp {

// An axis-aligned box.
struct Aabb3d {
    glm::dvec3 min;
    glm::dvec3 max;

    bool operator==(const Aabb3d &) const = default;
};

// Thrown when a file cannot be read or does not hold what it should.
class ReadError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

namespace detail {

// Reads the whole file at `path`.
inline std::vector<uint8_t> read_file(const std::filesystem::path &path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        throw ReadError("cannot open " + path.string());
    }
    const std::streamsize size = file.tellg();
    file.seekg(0);
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    if (!file.read(reinterpret_cast<char *>(bytes.data()), size)) {
        throw ReadError("cannot read " + path.string());
    }
    return bytes;
}

// Decodes a T from the start of `bytes`, which may hold more after it.
template <typename T>
T decode(const std::span<const uint8_t> bytes, const std::filesystem::path &path) {
    zpp::bits::in in(bytes);
    T value{};
    const auto result = in(value);
    if (zpp::bits::failure(result)) {
        throw ReadError("cannot decode " + path.string() + ": " + std::make_error_code(result).message());
    }
    return value;
}

// Decodes a T from the start of the file at `path`.
template <typename T>
T read_from_path(const std::filesystem::path &path) {
    const std::vector<uint8_t> bytes = read_file(path);
    return decode<T>(bytes, path);
}

} // namespace detail

} // namespace alp

namespace zpp::bits {

template <typename Archive, glm::length_t L, typename T, glm::qualifier Q>
auto serialize(Archive &archive, glm::vec<L, T, Q> &v) {
    return archive(std::span<T, L>(&v[0], L));
}

template <typename Archive>
auto serialize(Archive &archive, alp::Aabb3d &bounds) {
    return archive(bounds.min, bounds.max);
}

} // namespace zpp::bits
