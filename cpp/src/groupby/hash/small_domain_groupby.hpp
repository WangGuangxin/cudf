/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/groupby.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/stream>

#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace cudf::groupby::detail::hash {

std::optional<std::pair<std::unique_ptr<table>, std::vector<aggregation_result>>>
try_small_domain_groupby(table_view const& keys,
                         null_policy include_null_keys,
                         std::span<aggregation_request const> requests,
                         cuda::stream_ref stream,
                         cudf::memory_resources mr);

}  // namespace cudf::groupby::detail::hash
