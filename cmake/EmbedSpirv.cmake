# Converts a binary SPIR-V file (.spv) into a C++ header containing a uint32_t array.
# Usage: cmake -DINPUT_SPV=... -DOUTPUT_HPP=... -DSYMBOL_NAME=... -P EmbedSpirv.cmake

if(NOT DEFINED INPUT_SPV OR NOT DEFINED OUTPUT_HPP OR NOT DEFINED SYMBOL_NAME)
  message(FATAL_ERROR "INPUT_SPV, OUTPUT_HPP, and SYMBOL_NAME must be defined")
endif()

file(READ "${INPUT_SPV}" HEX_DATA HEX)
string(LENGTH "${HEX_DATA}" HEX_LEN)
math(EXPR BYTE_LEN "${HEX_LEN} / 2")
math(EXPR REM "${BYTE_LEN} % 4")
if(NOT REM EQUAL 0)
  message(FATAL_ERROR "SPIR-V file ${INPUT_SPV} size (${BYTE_LEN}) is not a multiple of 4")
endif()

math(EXPR WORD_COUNT "${BYTE_LEN} / 4")

# Convert little-endian byte pairs into 0xWWZZYYXX words
string(REGEX REPLACE "([0-9a-f][0-9a-f])([0-9a-f][0-9a-f])([0-9a-f][0-9a-f])([0-9a-f][0-9a-f])"
       "0x\\4\\3\\2\\1u, " WORDS_STR "${HEX_DATA}")

file(WRITE "${OUTPUT_HPP}"
"// Auto-generated from ${INPUT_SPV} -- do not edit.
#pragma once
#include <cstddef>
#include <cstdint>

namespace si::vk::spirv {
inline constexpr uint32_t ${SYMBOL_NAME}[] = {
    ${WORDS_STR}
};
inline constexpr std::size_t ${SYMBOL_NAME}_words = ${WORD_COUNT};
} // namespace si::vk::spirv
")
