/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "small_domain_groupby.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/gather.hpp>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/grid_1d.cuh>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/span.hpp>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda/buffer>

#include <array>
#include <cstdint>
#include <limits>

namespace cudf::groupby::detail::hash {

namespace {

constexpr int MAX_SMALL_DOMAIN = 64;
constexpr int MAX_SMALL_VALS   = 8;
constexpr int MAX_SMALL_AGGS   = 16;
constexpr int SMALL_BLOCK_SIZE = 256;

CUDF_KERNEL void init_small_domain_kernel(unsigned long long* __restrict__ g_sums,
                                          uint32_t* __restrict__ g_val_counts,
                                          uint32_t* __restrict__ g_grp_counts,
                                          int32_t* __restrict__ g_first_row)
{
  int const tid = static_cast<int>(threadIdx.x);
  for (int i = tid; i < MAX_SMALL_DOMAIN * MAX_SMALL_VALS; i += SMALL_BLOCK_SIZE) {
    g_sums[i]       = 0ULL;
    g_val_counts[i] = 0U;
  }
  if (tid < MAX_SMALL_DOMAIN) {
    g_grp_counts[tid] = 0U;
    g_first_row[tid]  = cuda::std::numeric_limits<int32_t>::max();
  }
}

struct small_key_desc {
  void const* data{};
  bitmask_type const* null_mask{};
  size_type offset{0};
  int32_t base_card{0};
  int32_t null_slot{-1};
  int32_t dom{1};
  uint8_t width{0};  // 0=BOOL8, 1=INT8, 2=INT16, 4=INT32
};

struct small_val_desc {
  void const* data{};
  bitmask_type const* null_mask{};
  size_type offset{0};
  uint8_t width{0};  // 0=BOOL8, 1=INT8, 2=INT16, 4=INT32/DEC32, 8=INT64/DEC64
  bool need_sum{false};
  bool need_valid_count{false};
};

__device__ __forceinline__ int32_t load_key_slot(small_key_desc const& k, size_type row)
{
  auto const idx = k.offset + row;
  if (k.null_mask != nullptr && !cudf::bit_is_set(k.null_mask, idx)) { return k.null_slot; }
  int32_t v = 0;
  switch (k.width) {
    case 0: v = static_cast<int32_t>(static_cast<bool const*>(k.data)[idx]); break;
    case 1: v = static_cast<int32_t>(static_cast<int8_t const*>(k.data)[idx]); break;
    case 2: v = static_cast<int32_t>(static_cast<int16_t const*>(k.data)[idx]); break;
    default: v = static_cast<int32_t const*>(k.data)[idx]; break;
  }
  return (v >= 0 && v < k.base_card) ? v : -1;
}

__device__ __forceinline__ int64_t load_val_i64(small_val_desc const& v, size_type row)
{
  auto const idx = v.offset + row;
  switch (v.width) {
    case 0: return static_cast<int64_t>(static_cast<bool const*>(v.data)[idx]);
    case 1: return static_cast<int64_t>(static_cast<int8_t const*>(v.data)[idx]);
    case 2: return static_cast<int64_t>(static_cast<int16_t const*>(v.data)[idx]);
    case 4: return static_cast<int64_t>(static_cast<int32_t const*>(v.data)[idx]);
    default: return static_cast<int64_t const*>(v.data)[idx];
  }
}

template <int NumKeys, bool AnyValNull>
CUDF_KERNEL void __launch_bounds__(SMALL_BLOCK_SIZE)
  small_domain_groupby_kernel(size_type num_rows,
                              int domain_size,
                              int num_vals,
                              cuda::std::array<small_key_desc, 2> keys,
                              cuda::std::array<small_val_desc, MAX_SMALL_VALS> vals,
                              unsigned long long* __restrict__ g_sums,
                              uint32_t* __restrict__ g_val_counts,
                              uint32_t* __restrict__ g_grp_counts,
                              int32_t* __restrict__ g_first_row)
{
  __shared__ unsigned long long sh_sums[MAX_SMALL_DOMAIN][MAX_SMALL_VALS];
  __shared__ uint32_t sh_val_counts[MAX_SMALL_DOMAIN][MAX_SMALL_VALS];
  __shared__ uint32_t sh_grp_counts[MAX_SMALL_DOMAIN];
  __shared__ int32_t sh_first_row[MAX_SMALL_DOMAIN];

  int const tid = static_cast<int>(threadIdx.x);
  for (int idx = tid; idx < MAX_SMALL_DOMAIN * MAX_SMALL_VALS; idx += SMALL_BLOCK_SIZE) {
    int const b     = idx / MAX_SMALL_VALS;
    int const v     = idx % MAX_SMALL_VALS;
    sh_sums[b][v]   = 0ULL;
    if constexpr (AnyValNull) { sh_val_counts[b][v] = 0U; }
  }
  if (tid < MAX_SMALL_DOMAIN) {
    sh_grp_counts[tid] = 0U;
    sh_first_row[tid]  = cuda::std::numeric_limits<int32_t>::max();
  }
  __syncthreads();

  auto const block  = cooperative_groups::this_thread_block();
  auto const warp   = cooperative_groups::tiled_partition<32>(block);
  auto const stride = static_cast<size_type>(blockDim.x) * static_cast<size_type>(gridDim.x);

  if constexpr (!AnyValNull) {
    auto const lane      = static_cast<size_type>(warp.thread_rank());
    auto const warp_base = static_cast<size_type>(blockIdx.x) * SMALL_BLOCK_SIZE +
                           static_cast<size_type>(tid - warp.thread_rank());
    for (size_type base_r = warp_base; base_r < num_rows; base_r += stride) {
      size_type const r = base_r + lane;
      int32_t bucket    = -1;
      if (r < num_rows) {
        int32_t const k0 = load_key_slot(keys[0], r);
        if (k0 >= 0) {
          if constexpr (NumKeys == 2) {
            int32_t const k1 = load_key_slot(keys[1], r);
            if (k1 >= 0) { bucket = k0 * keys[1].dom + k1; }
          } else {
            bucket = k0;
          }
        }
      }
      auto const peer_group = cooperative_groups::labeled_partition(warp, bucket);
      if (bucket >= 0) {
        bool const is_leader = (peer_group.thread_rank() == 0);
        if (is_leader) {
          atomicAdd_block(&sh_grp_counts[bucket], static_cast<uint32_t>(peer_group.size()));
          if (r < sh_first_row[bucket]) { atomicMin_block(&sh_first_row[bucket], r); }
        }
        for (int v = 0; v < num_vals; ++v) {
          if (vals[v].need_sum) {
            int64_t const warp_sum = cooperative_groups::reduce(
              peer_group, load_val_i64(vals[v], r), cooperative_groups::plus<int64_t>{});
            if (is_leader) {
              atomicAdd_block(&sh_sums[bucket][v], static_cast<unsigned long long>(warp_sum));
            }
          }
        }
      }
    }
  } else {
    for (size_type r = static_cast<size_type>(blockIdx.x) * SMALL_BLOCK_SIZE + tid; r < num_rows;
         r += stride) {
      int32_t const k0 = load_key_slot(keys[0], r);
      if (k0 < 0) { continue; }
      int32_t bucket = k0;
      if constexpr (NumKeys == 2) {
        int32_t const k1 = load_key_slot(keys[1], r);
        if (k1 < 0) { continue; }
        bucket = k0 * keys[1].dom + k1;
      }

      atomicAdd_block(&sh_grp_counts[bucket], 1U);
      if (r < sh_first_row[bucket]) { atomicMin_block(&sh_first_row[bucket], r); }

      for (int v = 0; v < num_vals; ++v) {
        auto const& vd = vals[v];
        if (vd.null_mask != nullptr && !cudf::bit_is_set(vd.null_mask, vd.offset + r)) { continue; }
        if (vd.need_valid_count) { atomicAdd_block(&sh_val_counts[bucket][v], 1U); }
        if (vd.need_sum) {
          auto const x = static_cast<unsigned long long>(load_val_i64(vd, r));
          atomicAdd_block(&sh_sums[bucket][v], x);
        }
      }
    }
  }
  __syncthreads();

  if (tid < domain_size && sh_grp_counts[tid] > 0U) {
    atomicAdd(&g_grp_counts[tid], sh_grp_counts[tid]);
    atomicMin(&g_first_row[tid], sh_first_row[tid]);
    for (int v = 0; v < num_vals; ++v) {
      if (vals[v].need_sum) { atomicAdd(&g_sums[tid * MAX_SMALL_VALS + v], sh_sums[tid][v]); }
      if constexpr (AnyValNull) {
        if (vals[v].need_valid_count) {
          atomicAdd(&g_val_counts[tid * MAX_SMALL_VALS + v], sh_val_counts[tid][v]);
        }
      }
    }
  }
}

CUDF_KERNEL void compact_small_domain_kernel(int domain_size,
                                             uint32_t const* __restrict__ g_grp_counts,
                                             int32_t const* __restrict__ g_first_row,
                                             size_type* __restrict__ out_gather_rows,
                                             int32_t* __restrict__ out_buckets,
                                             size_type* __restrict__ out_num_groups)
{
  if (threadIdx.x == 0) {
    size_type g = 0;
    for (int b = 0; b < domain_size; ++b) {
      if (g_grp_counts[b] > 0U) {
        out_gather_rows[g] = g_first_row[b];
        out_buckets[g]     = b;
        ++g;
      }
    }
    *out_num_groups = g;
  }
}

struct out_agg_desc {
  void* out_data{};
  bitmask_type* out_mask{};
  size_type* out_null_count{};
  int32_t val_slot{-1};
  uint8_t kind_tag{0};  // 0=COUNT_ALL, 1=COUNT_VALID_NONNULL, 2=COUNT_VALID_NULLABLE, 3=SUM64, 4=SUM32
};

CUDF_KERNEL void write_small_domain_outputs_kernel(
  size_type num_groups,
  int num_aggs,
  int32_t const* __restrict__ compact_buckets,
  unsigned long long const* __restrict__ g_sums,
  uint32_t const* __restrict__ g_val_counts,
  uint32_t const* __restrict__ g_grp_counts,
  cuda::std::array<out_agg_desc, MAX_SMALL_AGGS> aggs)
{
  int const a = static_cast<int>(blockIdx.x);
  if (a >= num_aggs) { return; }
  auto const& desc = aggs[a];
  int const tid    = static_cast<int>(threadIdx.x);

  if (tid < num_groups) {
    int32_t const b = compact_buckets[tid];
    switch (desc.kind_tag) {
      case 0:
      case 1:
        static_cast<size_type*>(desc.out_data)[tid] = static_cast<size_type>(g_grp_counts[b]);
        break;
      case 2:
        static_cast<size_type*>(desc.out_data)[tid] =
          static_cast<size_type>(g_val_counts[b * MAX_SMALL_VALS + desc.val_slot]);
        break;
      case 3:
        static_cast<int64_t*>(desc.out_data)[tid] =
          static_cast<int64_t>(g_sums[b * MAX_SMALL_VALS + desc.val_slot]);
        break;
      case 4:
        static_cast<int32_t*>(desc.out_data)[tid] =
          static_cast<int32_t>(static_cast<int64_t>(g_sums[b * MAX_SMALL_VALS + desc.val_slot]));
        break;
    }
  }

  if (desc.out_mask != nullptr && tid == 0) {
    uint64_t mask64       = 0ULL;
    size_type valid_total = 0;
    for (size_type g = 0; g < num_groups; ++g) {
      int32_t const b = compact_buckets[g];
      if (g_val_counts[b * MAX_SMALL_VALS + desc.val_slot] > 0U) {
        mask64 |= (1ULL << g);
        ++valid_total;
      }
    }
    desc.out_mask[0] = static_cast<bitmask_type>(mask64 & 0xFFFFFFFFULL);
    if (num_groups > 32) {
      desc.out_mask[1] = static_cast<bitmask_type>((mask64 >> 32) & 0xFFFFFFFFULL);
    }
    *desc.out_null_count = num_groups - valid_total;
  }
}

bool classify_key_col(column_view const& col, null_policy include_null_keys, small_key_desc& out)
{
  if (col.type().id() == type_id::DICTIONARY32) {
    dictionary_column_view const dcv(col);
    auto const idx_id = dcv.indices().type().id();
    uint8_t width     = 0;
    if (idx_id == type_id::INT8) {
      width = 1;
    } else if (idx_id == type_id::INT16) {
      width = 2;
    } else if (idx_id == type_id::INT32) {
      width = 4;
    } else {
      return false;
    }
    auto const card = dcv.keys_size();
    if (card < 0 || card > MAX_SMALL_DOMAIN) { return false; }
    bool const has_nulls   = col.has_nulls();
    int32_t const null_slt = (has_nulls && include_null_keys == null_policy::INCLUDE) ? card : -1;
    int32_t const dom      = card + (null_slt >= 0 ? 1 : 0);
    if (dom <= 0 || dom > MAX_SMALL_DOMAIN) { return false; }
    out = small_key_desc{
      dcv.indices().head(), col.null_mask(), col.offset(), card, null_slt, dom, width};
    return true;
  }
  if (col.type().id() == type_id::BOOL8) {
    bool const has_nulls   = col.has_nulls();
    int32_t const null_slt = (has_nulls && include_null_keys == null_policy::INCLUDE) ? 2 : -1;
    int32_t const dom      = 2 + (null_slt >= 0 ? 1 : 0);
    out = small_key_desc{col.head(), col.null_mask(), col.offset(), 2, null_slt, dom, 0};
    return true;
  }
  return false;
}

bool classify_sum_val_width(type_id id, uint8_t& width_out)
{
  switch (id) {
    case type_id::BOOL8: width_out = 0; return true;
    case type_id::INT8: width_out = 1; return true;
    case type_id::INT16: width_out = 2; return true;
    case type_id::INT32:
    case type_id::DECIMAL32: width_out = 4; return true;
    case type_id::INT64:
    case type_id::DECIMAL64: width_out = 8; return true;
    default: return false;
  }
}

}  // namespace

std::optional<std::pair<std::unique_ptr<table>, std::vector<aggregation_result>>>
try_small_domain_groupby(table_view const& keys,
                         null_policy include_null_keys,
                         std::span<aggregation_request const> requests,
                         cuda::stream_ref stream,
                         cudf::memory_resources mr)
{
  auto const num_rows     = keys.num_rows();
  auto const num_key_cols = keys.num_columns();
  if (num_rows < 4096 || num_key_cols < 1 || num_key_cols > 2 || requests.empty()) {
    return std::nullopt;
  }

  cuda::std::array<small_key_desc, 2> key_descs{};
  for (size_type k = 0; k < num_key_cols; ++k) {
    if (!classify_key_col(keys.column(k), include_null_keys, key_descs[k])) {
      return std::nullopt;
    }
  }
  int const domain_size =
    (num_key_cols == 1) ? key_descs[0].dom : (key_descs[0].dom * key_descs[1].dom);
  if (domain_size <= 0 || domain_size > MAX_SMALL_DOMAIN) { return std::nullopt; }

  cuda::std::array<small_val_desc, MAX_SMALL_VALS> val_descs{};
  int num_vals      = 0;
  bool any_val_null = false;

  struct req_agg_map {
    int32_t val_slot{-1};
    aggregation::Kind kind{};
    data_type out_type{};
    bool nullable_sum{false};
    bool nullable_count_valid{false};
  };
  std::vector<std::vector<req_agg_map>> mapped_requests(requests.size());
  int total_aggs = 0;

  auto find_or_add_val = [&](column_view const& vcol, bool need_sum, bool need_vc) -> int {
    uint8_t w = 0;
    if (need_sum && !classify_sum_val_width(vcol.type().id(), w)) { return -1; }
    void const* ptr          = need_sum ? vcol.head() : nullptr;
    bitmask_type const* mask = vcol.has_nulls() ? vcol.null_mask() : nullptr;
    for (int i = 0; i < num_vals; ++i) {
      if (val_descs[i].data == ptr && val_descs[i].null_mask == mask &&
          val_descs[i].offset == vcol.offset() && (!need_sum || val_descs[i].width == w)) {
        val_descs[i].need_sum         = val_descs[i].need_sum || need_sum;
        val_descs[i].need_valid_count = val_descs[i].need_valid_count || need_vc;
        return i;
      }
    }
    if (num_vals >= MAX_SMALL_VALS) { return -1; }
    int const slot  = num_vals++;
    val_descs[slot] = small_val_desc{ptr, mask, vcol.offset(), w, need_sum, need_vc};
    if (mask != nullptr) { any_val_null = true; }
    return slot;
  };

  for (size_t r = 0; r < requests.size(); ++r) {
    auto const& req    = requests[r];
    auto const& vcol   = req.values;
    auto const vhas_nl = vcol.has_nulls();
    mapped_requests[r].reserve(req.aggregations.size());
    for (auto const& agg : req.aggregations) {
      ++total_aggs;
      if (agg->kind == aggregation::COUNT_ALL) {
        mapped_requests[r].push_back(
          {-1, aggregation::COUNT_ALL, data_type{type_to_id<size_type>()}, false, false});
      } else if (agg->kind == aggregation::COUNT_VALID) {
        if (!vhas_nl) {
          mapped_requests[r].push_back(
            {-1, aggregation::COUNT_VALID, data_type{type_to_id<size_type>()}, false, false});
        } else {
          int const slot = find_or_add_val(vcol, false, true);
          if (slot < 0) { return std::nullopt; }
          mapped_requests[r].push_back(
            {slot, aggregation::COUNT_VALID, data_type{type_to_id<size_type>()}, false, true});
        }
      } else if (agg->kind == aggregation::SUM) {
        int const slot = find_or_add_val(vcol, true, vhas_nl);
        if (slot < 0) { return std::nullopt; }
        auto const out_dt = (vcol.type().id() == type_id::DECIMAL32 ||
                             vcol.type().id() == type_id::DECIMAL64)
                              ? vcol.type()
                              : data_type{type_id::INT64};
        mapped_requests[r].push_back({slot, aggregation::SUM, out_dt, vhas_nl, false});
      } else {
        return std::nullopt;
      }
    }
  }
  if (total_aggs == 0 || total_aggs > MAX_SMALL_AGGS) { return std::nullopt; }

  auto const temp_mr = mr.get_temporary_mr();
  cuda::device_buffer<unsigned long long> d_sums(
    stream, temp_mr, MAX_SMALL_DOMAIN * MAX_SMALL_VALS, cuda::no_init);
  cuda::device_buffer<uint32_t> d_val_counts(
    stream, temp_mr, MAX_SMALL_DOMAIN * MAX_SMALL_VALS, cuda::no_init);
  cuda::device_buffer<uint32_t> d_grp_counts(stream, temp_mr, MAX_SMALL_DOMAIN, cuda::no_init);
  cuda::device_buffer<int32_t> d_first_row(stream, temp_mr, MAX_SMALL_DOMAIN, cuda::no_init);

  init_small_domain_kernel<<<1, SMALL_BLOCK_SIZE, 0, stream.get()>>>(
    d_sums.data(), d_val_counts.data(), d_grp_counts.data(), d_first_row.data());

  auto const max_blocks =
    std::min<size_type>((num_rows + SMALL_BLOCK_SIZE - 1) / SMALL_BLOCK_SIZE, 1024);
  if (num_key_cols == 1) {
    if (any_val_null) {
      small_domain_groupby_kernel<1, true><<<max_blocks, SMALL_BLOCK_SIZE, 0, stream.get()>>>(
        num_rows,
        domain_size,
        num_vals,
        key_descs,
        val_descs,
        d_sums.data(),
        d_val_counts.data(),
        d_grp_counts.data(),
        d_first_row.data());
    } else {
      small_domain_groupby_kernel<1, false><<<max_blocks, SMALL_BLOCK_SIZE, 0, stream.get()>>>(
        num_rows,
        domain_size,
        num_vals,
        key_descs,
        val_descs,
        d_sums.data(),
        d_val_counts.data(),
        d_grp_counts.data(),
        d_first_row.data());
    }
  } else {
    if (any_val_null) {
      small_domain_groupby_kernel<2, true><<<max_blocks, SMALL_BLOCK_SIZE, 0, stream.get()>>>(
        num_rows,
        domain_size,
        num_vals,
        key_descs,
        val_descs,
        d_sums.data(),
        d_val_counts.data(),
        d_grp_counts.data(),
        d_first_row.data());
    } else {
      small_domain_groupby_kernel<2, false><<<max_blocks, SMALL_BLOCK_SIZE, 0, stream.get()>>>(
        num_rows,
        domain_size,
        num_vals,
        key_descs,
        val_descs,
        d_sums.data(),
        d_val_counts.data(),
        d_grp_counts.data(),
        d_first_row.data());
    }
  }

  cuda::device_buffer<size_type> d_gather_rows(stream, temp_mr, MAX_SMALL_DOMAIN, cuda::no_init);
  cuda::device_buffer<int32_t> d_compact_buckets(stream, temp_mr, MAX_SMALL_DOMAIN, cuda::no_init);
  cuda::device_buffer<size_type> d_num_groups(stream, temp_mr, 1, cuda::no_init);

  compact_small_domain_kernel<<<1, 32, 0, stream.get()>>>(domain_size,
                                                          d_grp_counts.data(),
                                                          d_first_row.data(),
                                                          d_gather_rows.data(),
                                                          d_compact_buckets.data(),
                                                          d_num_groups.data());

  size_type num_groups = 0;
  cudf::detail::cuda_memcpy(host_span<size_type>{&num_groups, 1},
                            device_span<size_type const>{d_num_groups.data(), 1},
                            stream);
  if (num_groups == 0) { return std::nullopt; }

  column_view const gather_map(
    data_type{type_to_id<size_type>()}, num_groups, d_gather_rows.data(), nullptr, 0);
  auto distinct_keys = cudf::detail::gather(keys,
                                            gather_map,
                                            out_of_bounds_policy::DONT_CHECK,
                                            cudf::negative_index_policy::NOT_ALLOWED,
                                            stream,
                                            mr);

  std::vector<aggregation_result> out_results(requests.size());
  cuda::std::array<out_agg_desc, MAX_SMALL_AGGS> h_aggs{};
  int agg_cursor = 0;
  struct mask_fixup {
    column* col;
    cuda::device_buffer<bitmask_type> mask;
    size_t null_idx;
  };
  std::vector<mask_fixup> fixups;
  cuda::device_buffer<size_type> d_null_counts(stream, temp_mr, total_aggs, cuda::no_init);

  for (size_t r = 0; r < requests.size(); ++r) {
    out_results[r].results.reserve(mapped_requests[r].size());
    for (auto const& m : mapped_requests[r]) {
      auto col = make_fixed_width_column(
        m.out_type, num_groups, mask_state::UNALLOCATED, stream, mr.get_output_mr());
      out_agg_desc desc{};
      desc.out_data = col->mutable_view().head();
      desc.val_slot = m.val_slot;
      if (m.kind == aggregation::COUNT_ALL) {
        desc.kind_tag = 0;
      } else if (m.kind == aggregation::COUNT_VALID) {
        desc.kind_tag = m.nullable_count_valid ? 2 : 1;
      } else {
        desc.kind_tag = (m.out_type.id() == type_id::DECIMAL32) ? 4 : 3;
        if (m.nullable_sum) {
          auto mask =
            cudf::create_null_mask(num_groups, mask_state::ALL_VALID, stream, mr.get_output_mr());
          desc.out_mask       = static_cast<bitmask_type*>(mask.data());
          size_t const nidx   = fixups.size();
          desc.out_null_count = d_null_counts.data() + nidx;
          fixups.push_back({col.get(), std::move(mask), nidx});
        }
      }
      h_aggs[agg_cursor++] = desc;
      out_results[r].results.push_back(std::move(col));
    }
  }

  write_small_domain_outputs_kernel<<<static_cast<uint32_t>(agg_cursor), 64, 0, stream.get()>>>(
    num_groups,
    agg_cursor,
    d_compact_buckets.data(),
    d_sums.data(),
    d_val_counts.data(),
    d_grp_counts.data(),
    h_aggs);

  if (!fixups.empty()) {
    std::vector<size_type> h_null_counts(fixups.size(), 0);
    cudf::detail::cuda_memcpy(host_span<size_type>{h_null_counts},
                              device_span<size_type const>{d_null_counts.data(), fixups.size()},
                              stream);
    for (auto& fx : fixups) {
      auto const nc = h_null_counts[fx.null_idx];
      if (nc > 0) { fx.col->set_null_mask(std::move(fx.mask), nc); }
    }
  }

  return std::make_pair(std::move(distinct_keys), std::move(out_results));
}

}  // namespace cudf::groupby::detail::hash
