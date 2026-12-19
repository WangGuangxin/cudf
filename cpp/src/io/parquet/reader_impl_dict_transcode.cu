/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "reader_impl.hpp"

#include <cudf/ast/detail/expression_transformer.hpp>
#include <cudf/ast/expressions.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/utilities/buffer_factories.hpp>
#include <cudf/dictionary/detail/encode.hpp>
#include <cudf/dictionary/dictionary_factories.hpp>
#include <cudf/reduction/detail/distinct_count.hpp>
#include <cudf/strings/detail/strings_column_factories.cuh>
#include <cudf/types.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda/iterator>
#include <thrust/binary_search.h>
#include <thrust/execution_policy.h>

#include <algorithm>
#include <format>
#include <functional>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cudf::io::parquet::detail {

namespace {

[[nodiscard]] bool is_byte_array_string_chunk(ColumnChunkDesc const& chunk)
{
  return is_string_col(chunk) and chunk.physical_type == Type::BYTE_ARRAY;
}

struct column_eligibility {
  bool has_string_buffer = false;
  bool has_any_chunk     = false;
  bool all_chunks_string = true;
  bool all_pages_dict    = true;

  [[nodiscard]] bool is_eligible() const
  {
    return has_string_buffer and has_any_chunk and all_chunks_string and all_pages_dict;
  }
};

void update_from_chunk(column_eligibility& e, ColumnChunkDesc const& chunk)
{
  e.has_any_chunk = true;
  if (chunk.max_nesting_depth != 1 or chunk.max_level[level_type::REPETITION] != 0 or
      not is_byte_array_string_chunk(chunk) or chunk.num_dict_pages < 1) {
    e.all_chunks_string = false;
  }
}

[[nodiscard]] std::vector<column_eligibility> compute_dict_transcode_eligibility(
  pass_intermediate_data const& pass,
  std::vector<input_column_info> const& input_columns,
  std::vector<cudf::io::detail::inline_column_buffer> const& output_buffers)
{
  auto const num_input_cols = input_columns.size();
  std::vector<column_eligibility> elig(num_input_cols);

  std::transform(
    input_columns.begin(), input_columns.end(), elig.begin(), [&](input_column_info const& col) {
      column_eligibility e{};
      e.has_string_buffer =
        col.nesting_depth() == 1 and output_buffers[col.nesting[0]].type.id() == type_id::STRING;
      return e;
    });

  for (auto const& chunk : pass.chunks) {
    auto const col_idx = chunk.src_col_index;
    update_from_chunk(elig[col_idx], chunk);
  }

  for (auto const& page : pass.pages) {
    if ((page.flags & PAGEINFO_FLAGS_DICTIONARY) != 0) { continue; }
    auto const chunk_idx = page.chunk_idx;
    auto const col_idx   = pass.chunks[chunk_idx].src_col_index;
    if (not is_dictionary_encoding(page.encoding)) { elig[col_idx].all_pages_dict = false; }
  }

  return elig;
}

[[nodiscard]] std::unique_ptr<column> make_keys_column_from_index_pairs(
  string_index_pair const* begin,
  size_type entry_count,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  if (entry_count <= 0) { return cudf::make_empty_column(data_type{type_id::STRING}); }
  return cudf::strings::detail::make_strings_column(begin, begin + entry_count, stream, mr);
}

struct stacked_key_gather_fn {
  string_index_pair const* str_dict_index;
  cudf::device_span<size_type const> key_counts_prefix;
  cudf::device_span<size_type const> key_base_offsets;

  __device__ string_index_pair operator()(size_type stacked_pos) const
  {
    auto const it    = thrust::upper_bound(
      thrust::seq, key_counts_prefix.begin(), key_counts_prefix.end(), stacked_pos);
    auto const k     = static_cast<size_type>(it - key_counts_prefix.begin() - 1);
    auto const local = stacked_pos - key_counts_prefix[k];
    return str_dict_index[key_base_offsets[k] + local];
  }
};

constexpr int MAX_FAST_DICT_CHUNKS = 64;
constexpr int MAX_FAST_DICT_KEYS   = 1024;

__device__ __forceinline__ int cmp_index_pair(string_index_pair const& a,
                                              string_index_pair const& b)
{
  auto const n = a.second < b.second ? a.second : b.second;
  for (size_type i = 0; i < n; ++i) {
    auto const ca = static_cast<uint8_t>(a.first[i]);
    auto const cb = static_cast<uint8_t>(b.first[i]);
    if (ca != cb) { return ca < cb ? -1 : 1; }
  }
  return (a.second < b.second) ? -1 : (a.second > b.second ? 1 : 0);
}

CUDF_KERNEL void __launch_bounds__(256)
  compact_small_dict_keys_kernel(string_index_pair const* __restrict__ str_dict_index,
                                 int num_chunks,
                                 cuda::std::array<size_type, MAX_FAST_DICT_CHUNKS> base_offsets,
                                 cuda::std::array<size_type, MAX_FAST_DICT_CHUNKS + 1> counts_prefix,
                                 int32_t* __restrict__ out_remap,
                                 string_index_pair* __restrict__ out_unique_pairs,
                                 size_type* __restrict__ out_meta)
{
  __shared__ string_index_pair sh_all[MAX_FAST_DICT_KEYS];
  __shared__ uint16_t sh_uniq_idx[MAX_FAST_DICT_KEYS];
  __shared__ uint16_t sh_sorted_idx[MAX_FAST_DICT_KEYS];
  __shared__ uint8_t sh_first[MAX_FAST_DICT_KEYS];
  __shared__ int sh_num_uniq;

  int const tid        = static_cast<int>(threadIdx.x);
  int const total_keys = static_cast<int>(counts_prefix[num_chunks]);

  for (int p = tid; p < total_keys; p += 256) {
    int lo = 0, hi = num_chunks;
    while (lo + 1 < hi) {
      int const mid = (lo + hi) >> 1;
      if (counts_prefix[mid] <= p) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    sh_all[p] = str_dict_index[base_offsets[lo] + (p - counts_prefix[lo])];
  }
  __syncthreads();

  for (int p = tid; p < total_keys; p += 256) {
    auto const cur = sh_all[p];
    bool dup       = false;
    for (int q = 0; q < p; ++q) {
      if (cur.second == sh_all[q].second && cmp_index_pair(cur, sh_all[q]) == 0) {
        dup = true;
        break;
      }
    }
    sh_first[p] = dup ? 0U : 1U;
  }
  __syncthreads();

  if (tid == 0) {
    int u = 0;
    for (int p = 0; p < total_keys; ++p) {
      if (sh_first[p] != 0U) { sh_uniq_idx[u++] = static_cast<uint16_t>(p); }
    }
    sh_num_uniq = u;
  }
  __syncthreads();

  int const num_uniq = sh_num_uniq;
  for (int u = tid; u < num_uniq; u += 256) {
    auto const cur_idx = sh_uniq_idx[u];
    auto const cur     = sh_all[cur_idx];
    int rank           = 0;
    for (int v = 0; v < num_uniq; ++v) {
      if (v != u && cmp_index_pair(sh_all[sh_uniq_idx[v]], cur) < 0) { ++rank; }
    }
    sh_sorted_idx[rank] = cur_idx;
  }
  __syncthreads();

  for (int u = tid; u < num_uniq; u += 256) {
    out_unique_pairs[u] = sh_all[sh_sorted_idx[u]];
  }

  for (int p = tid; p < total_keys; p += 256) {
    auto const cur = sh_all[p];
    int lo = 0, hi = num_uniq - 1, found = 0;
    while (lo <= hi) {
      int const mid = (lo + hi) >> 1;
      int const c   = cmp_index_pair(sh_all[sh_sorted_idx[mid]], cur);
      if (c == 0) {
        found = mid;
        break;
      } else if (c < 0) {
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    out_remap[p] = found;
  }

  if (tid == 0) {
    size_type total_chars = 0;
    for (int u = 0; u < num_uniq; ++u) {
      total_chars += sh_all[sh_sorted_idx[u]].second;
    }
    out_meta[0] = static_cast<size_type>(num_uniq);
    out_meta[1] = total_chars;
  }
}

CUDF_KERNEL void __launch_bounds__(256)
  materialize_small_dict_strings_kernel(int num_uniq,
                                        string_index_pair const* __restrict__ unique_pairs,
                                        size_type* __restrict__ out_offsets,
                                        char* __restrict__ out_chars)
{
  __shared__ size_type sh_offs[MAX_FAST_DICT_KEYS + 1];
  int const tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    size_type cur = 0;
    sh_offs[0]    = 0;
    for (int u = 0; u < num_uniq; ++u) {
      cur += unique_pairs[u].second;
      sh_offs[u + 1] = cur;
    }
  }
  __syncthreads();

  for (int u = tid; u <= num_uniq; u += 256) {
    out_offsets[u] = sh_offs[u];
  }
  for (int u = tid; u < num_uniq; u += 256) {
    auto const pair = unique_pairs[u];
    char* dst       = out_chars + sh_offs[u];
    for (size_type b = 0; b < pair.second; ++b) {
      dst[b] = pair.first[b];
    }
  }
}

class referenced_columns_collector : public ast::detail::expression_transformer {
 public:
  referenced_columns_collector(std::optional<std::reference_wrapper<ast::expression const>> expr,
                               size_t num_columns)
    : _columns(num_columns, false)
  {
    if (expr.has_value()) { expr.value().get().accept(*this); }
  }

  std::reference_wrapper<ast::expression const> visit(ast::literal const& expr) override
  {
    return expr;
  }

  std::reference_wrapper<ast::expression const> visit(ast::column_reference const& expr) override
  {
    auto const idx = expr.get_column_index();
    CUDF_EXPECTS(idx >= 0 and std::cmp_less(idx, _columns.size()),
                 std::format("Parquet filter references an out of range column index {}", idx),
                 std::out_of_range);
    _columns[idx] = true;
    return expr;
  }

  std::reference_wrapper<ast::expression const> visit(ast::column_name_reference const&) override
  {
    CUDF_FAIL("Column name references are resolved before the filter is converted");
  }

  std::reference_wrapper<ast::expression const> visit(ast::operation const& expr) override
  {
    std::ignore = visit_operands(expr.get_operands());
    return expr;
  }

  [[nodiscard]] std::vector<bool> columns() && { return std::move(_columns); }

 private:
  std::vector<bool> _columns;
};

}  // namespace

void reader_impl::prepare_dict_transcode(read_mode mode)
{
  CUDF_FUNC_RANGE();
  (void)mode;

  auto const num_input_cols = _input_columns.size();
  _dict_transcode_eligible.assign(num_input_cols, false);
  _dict_transcode_index_types.assign(num_input_cols, data_type{type_id::INT32});
  _dict_transcode_keys.clear();
  _dict_transcode_keys.resize(num_input_cols);
  _dict_transcode_remaps.clear();
  _dict_transcode_remaps.resize(num_input_cols);

  if (not has_output_dict_columns()) { return; }

  if (_options.skip_rows != 0 or _options.num_rows.has_value()) { return; }

  auto& pass    = *_pass_itm_data;
  auto& subpass = *pass.subpass;

  if (not subpass.single_subpass or pass.chunks.empty() or subpass.pages.size() == 0) { return; }

  auto const filter_columns =
    referenced_columns_collector{_expr_conv.get_converted_expr(), _output_buffers_template.size()}
      .columns();

  auto const elig =
    compute_dict_transcode_eligibility(pass, _input_columns, _output_buffers_template);
  for (std::size_t i = 0; i < elig.size(); ++i) {
    auto const top_level_index = static_cast<std::size_t>(_input_columns[i].nesting[0]);
    _dict_transcode_eligible[i] =
      elig[i].is_eligible() and
      is_dict_transcode_candidate(_output_buffers_template[top_level_index], top_level_index) and
      not filter_columns[top_level_index];
  }

  if (std::none_of(_dict_transcode_eligible.begin(), _dict_transcode_eligible.end(), std::identity{})) {
    return;
  }

  // Rewrite eligible data pages from STRING_DICT -> DICT_INT32 first; bail out if none matched.
  bool any_rewritten = false;
  std::for_each(subpass.pages.host_begin(), subpass.pages.host_end(), [&](PageInfo& page) {
    if ((page.flags & PAGEINFO_FLAGS_DICTIONARY) != 0) { return; }
    auto const chunk_idx = page.chunk_idx;
    auto const col_idx   = pass.chunks[chunk_idx].src_col_index;
    if (not _dict_transcode_eligible[col_idx]) { return; }
    if (page.kernel_mask == decode_kernel_mask::STRING_DICT) {
      page.kernel_mask = decode_kernel_mask::DICT_INT32;
      any_rewritten    = true;
    }
  });

  if (not any_rewritten) {
    _dict_transcode_eligible.assign(num_input_cols, false);
    return;
  }

  auto const key_mr = _expr_conv.get_converted_expr().has_value() ? _mr.as_temporary() : _mr;

  std::vector<size_type> chunk_dict_key_counts(pass.chunks.size(), 0);
  for (auto const& page : pass.pages) {
    if ((page.flags & PAGEINFO_FLAGS_DICTIONARY) == 0) { continue; }
    auto const chunk_idx = page.chunk_idx;
    if (chunk_idx < 0 or static_cast<size_t>(chunk_idx) >= pass.chunks.size()) { continue; }
    if (pass.chunks[chunk_idx].dict_page == nullptr) { continue; }
    chunk_dict_key_counts[chunk_idx] = static_cast<size_type>(page.num_input_values);
  }

  std::vector<std::vector<size_t>> chunks_by_input_col(num_input_cols);
  for (size_t c = 0; c < pass.chunks.size(); ++c) {
    auto const col = pass.chunks[c].src_col_index;
    if (col >= 0 and static_cast<size_t>(col) < num_input_cols) {
      chunks_by_input_col[col].push_back(c);
    }
  }

  // Pre-build unique dictionary keys and per-chunk remap tables BEFORE `decode_page_data` so the
  // Parquet RLE page decoder writes compact remapped INT8 / INT16 / INT32 indices in one single pass.
  for (size_t i = 0; i < num_input_cols; ++i) {
    if (not _dict_transcode_eligible[i]) { continue; }
    auto const& chunk_indices = chunks_by_input_col[i];
    if (chunk_indices.empty()) {
      _dict_transcode_eligible[i] = false;
      continue;
    }

    std::vector<size_type> chunk_key_counts(chunk_indices.size());
    std::transform(chunk_indices.begin(),
                   chunk_indices.end(),
                   chunk_key_counts.begin(),
                   [&](size_t chunk_idx) { return chunk_dict_key_counts[chunk_idx]; });

    std::unique_ptr<column> unique_keys;
    std::unique_ptr<column> stacked_to_unique;

    std::vector<size_type> key_counts_prefix(chunk_indices.size() + 1, 0);
    std::inclusive_scan(
      chunk_key_counts.begin(), chunk_key_counts.end(), key_counts_prefix.begin() + 1);
    auto const total_keys = key_counts_prefix.back();

    auto const key_offset_of = [&](size_t k) {
      return static_cast<size_type>(pass.chunks[chunk_indices[k]].str_dict_index -
                                    pass.str_dict_index.data());
    };

    if (total_keys > 0 && total_keys <= MAX_FAST_DICT_KEYS &&
        chunk_indices.size() <= static_cast<size_t>(MAX_FAST_DICT_CHUNKS)) {
      cuda::std::array<size_type, MAX_FAST_DICT_CHUNKS> base_arr{};
      cuda::std::array<size_type, MAX_FAST_DICT_CHUNKS + 1> pref_arr{};
      for (size_t k = 0; k < chunk_indices.size(); ++k) {
        base_arr[k] = key_offset_of(k);
        pref_arr[k] = key_counts_prefix[k];
      }
      pref_arr[chunk_indices.size()] = total_keys;

      stacked_to_unique = cudf::make_numeric_column(
        data_type{type_id::INT32}, total_keys, mask_state::UNALLOCATED, _stream, key_mr);
      cuda::device_buffer<string_index_pair> d_unique_pairs(
        _stream, key_mr.get_temporary_mr(), total_keys, cuda::no_init);
      cuda::device_buffer<size_type> d_meta(_stream, key_mr.get_temporary_mr(), 2, cuda::no_init);

      compact_small_dict_keys_kernel<<<1, 256, 0, _stream.get()>>>(
        pass.str_dict_index.data(),
        static_cast<int>(chunk_indices.size()),
        base_arr,
        pref_arr,
        stacked_to_unique->mutable_view().data<int32_t>(),
        d_unique_pairs.data(),
        d_meta.data());

      std::array<size_type, 2> h_meta{0, 0};
      cudf::detail::cuda_memcpy(
        cudf::host_span<size_type>{h_meta.data(), h_meta.size()},
        cudf::device_span<size_type const>{d_meta.data(), 2},
        _stream);

      auto const num_uniq    = h_meta[0];
      auto const total_chars = h_meta[1];
      if (num_uniq <= 0) {
        unique_keys = cudf::make_empty_column(data_type{type_id::STRING});
      } else {
        auto offsets_col = cudf::make_numeric_column(data_type{type_id::INT32},
                                                     num_uniq + 1,
                                                     mask_state::UNALLOCATED,
                                                     _stream,
                                                     key_mr.get_output_mr());
        cuda::device_buffer<char> chars_buf(
          _stream, key_mr.get_output_mr(), static_cast<size_t>(total_chars), cuda::no_init);
        materialize_small_dict_strings_kernel<<<1, 256, 0, _stream.get()>>>(
          num_uniq,
          d_unique_pairs.data(),
          offsets_col->mutable_view().data<size_type>(),
          chars_buf.data());
        unique_keys = cudf::make_strings_column(
          num_uniq,
          std::move(offsets_col),
          std::move(chars_buf),
          0,
          cudf::create_null_mask(0, mask_state::UNALLOCATED, _stream, key_mr.get_output_mr()));
      }

      auto const* remap_base = stacked_to_unique->view().data<int32_t>();
      for (size_t k = 0; k < chunk_indices.size(); ++k) {
        pass.chunks[chunk_indices[k]].dict_remap = remap_base + key_counts_prefix[k];
      }
    } else if (chunk_indices.size() == 1) {
      auto keys = make_keys_column_from_index_pairs(
        pass.chunks[chunk_indices[0]].str_dict_index, chunk_key_counts[0], _stream, key_mr);
      auto const num_distinct_keys = cudf::detail::distinct_count(
        keys->view(), null_policy::INCLUDE, nan_policy::NAN_IS_VALID, _stream, key_mr.as_temporary());
      if (num_distinct_keys == keys->size()) {
        unique_keys = std::move(keys);
      }
    }

    if (unique_keys == nullptr) {
      auto const contiguous =
        chunk_indices.size() == 1 or
        std::all_of(cuda::counting_iterator<size_t>{0},
                    cuda::counting_iterator{chunk_indices.size() - 1},
                    [&](size_t k) {
                      return key_offset_of(k + 1) == key_offset_of(k) + chunk_key_counts[k];
                    });

      std::unique_ptr<column> stacked_keys_owner;
      if (contiguous) {
        stacked_keys_owner = make_keys_column_from_index_pairs(
          pass.chunks[chunk_indices[0]].str_dict_index, total_keys, _stream, key_mr.as_temporary());
      } else {
        std::vector<size_type> key_base_offsets(chunk_indices.size());
        for (size_t k = 0; k < chunk_indices.size(); ++k) {
          key_base_offsets[k] = key_offset_of(k);
        }
        cuda::device_buffer<size_type> d_key_counts_prefix(
          _stream, key_mr.get_temporary_mr(), key_counts_prefix.size(), cuda::no_init);
        cuda::device_buffer<size_type> d_key_base_offsets(
          _stream, key_mr.get_temporary_mr(), key_base_offsets.size(), cuda::no_init);
        cudf::detail::cuda_memcpy<size_type>(
          cudf::device_span<size_type>{d_key_counts_prefix.data(), d_key_counts_prefix.size()},
          cudf::host_span<size_type const>{key_counts_prefix},
          _stream);
        cudf::detail::cuda_memcpy<size_type>(
          cudf::device_span<size_type>{d_key_base_offsets.data(), d_key_base_offsets.size()},
          cudf::host_span<size_type const>{key_base_offsets},
          _stream);
        auto const keys_begin = cudf::detail::make_counting_transform_iterator(
          size_type{0},
          stacked_key_gather_fn{pass.str_dict_index.data(),
                                cudf::device_span<size_type const>{d_key_counts_prefix.data(),
                                                                   d_key_counts_prefix.size()},
                                cudf::device_span<size_type const>{d_key_base_offsets.data(),
                                                                   d_key_base_offsets.size()}});
        stacked_keys_owner = cudf::strings::detail::make_strings_column(
          keys_begin, keys_begin + total_keys, _stream, key_mr.as_temporary());
      }

      auto encoded = cudf::dictionary::detail::encode(
        stacked_keys_owner->view(), data_type{type_id::INT32}, _stream, key_mr);
      auto encoded_contents = encoded->release();
      stacked_to_unique =
        std::move(encoded_contents.children[dictionary_column_view::indices_column_index]);
      unique_keys =
        std::move(encoded_contents.children[dictionary_column_view::keys_column_index]);

      auto const* remap_base = stacked_to_unique->view().data<int32_t>();
      for (size_t k = 0; k < chunk_indices.size(); ++k) {
        pass.chunks[chunk_indices[k]].dict_remap = remap_base + key_counts_prefix[k];
      }
    }

    auto const num_unique = unique_keys->size();
    auto const [idx_type, idx_width] = [&]() -> std::pair<data_type, uint8_t> {
      if (num_unique <= 127) { return {data_type{type_id::INT8}, uint8_t{1}}; }
      if (num_unique <= 32767) { return {data_type{type_id::INT16}, uint8_t{2}}; }
      return {data_type{type_id::INT32}, uint8_t{4}};
    }();

    for (size_t const chunk_idx : chunk_indices) {
      pass.chunks[chunk_idx].dict_index_width = idx_width;
    }

    _dict_transcode_index_types[i]                     = idx_type;
    _output_buffers[_input_columns[i].nesting[0]].type = idx_type;
    _dict_transcode_keys[i]                            = std::move(unique_keys);
    _dict_transcode_remaps[i]                          = std::move(stacked_to_unique);
  }

  pass.chunks.host_to_device_async(_stream);
  subpass.pages.host_to_device_async(_stream);
  subpass.kernel_mask = std::transform_reduce(
    subpass.pages.host_begin(),
    subpass.pages.host_end(),
    uint32_t{0},
    std::bit_or<>{},
    [](PageInfo const& page) { return static_cast<uint32_t>(page.kernel_mask); });
}

void reader_impl::assemble_dict_transcoded_columns(
  std::vector<std::unique_ptr<column>>& out_columns,
  row_range const& read_info,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  (void)read_info;

  if (_pass_itm_data == nullptr) { return; }

  if (std::none_of(_dict_transcode_eligible.begin(), _dict_transcode_eligible.end(), std::identity{})) {
    return;
  }

  auto const& pass    = *_pass_itm_data;
  auto const& subpass = *pass.subpass;
  auto const is_last_output_chunk =
    (subpass.current_output_chunk + 1 >= subpass.output_chunk_read_info.size());

  for (size_t i = 0; i < _input_columns.size(); ++i) {
    if (not _dict_transcode_eligible[i]) { continue; }
    auto const out_idx  = static_cast<size_t>(_input_columns[i].nesting[0]);
    auto indices_owner  = std::move(out_columns[out_idx]);
    auto keys_col =
      is_last_output_chunk
        ? std::move(_dict_transcode_keys[i])
        : std::make_unique<column>(_dict_transcode_keys[i]->view(), _stream, mr);
    out_columns[out_idx] =
      cudf::make_dictionary_column(std::move(keys_col), std::move(indices_owner), _stream, mr);
  }
}

}  // namespace cudf::io::parquet::detail
