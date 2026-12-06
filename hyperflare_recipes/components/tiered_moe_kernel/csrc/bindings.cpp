// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernels_decl.cuh"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("tiered_moe_init", &tiered_moe::tiered_moe_init);
    m.def("tiered_moe_demand_and_remap", &tiered_moe::tiered_moe_demand_and_remap);
    m.def("tiered_moe_demand_and_wait", &tiered_moe::tiered_moe_demand_and_wait);
    m.def("tiered_moe_direct_prefetch", &tiered_moe::tiered_moe_direct_prefetch);
    m.def("tiered_moe_predict_shadow_recur_and_issue", &tiered_moe::tiered_moe_predict_shadow_recur_and_issue);
    m.def("tiered_moe_embed_prefetch", &tiered_moe::tiered_moe_embed_prefetch);
    m.def("tiered_moe_wait_and_gather", &tiered_moe::tiered_moe_wait_and_gather);
    m.def("tiered_moe_wait_only", &tiered_moe::tiered_moe_wait_only);
    m.def("tiered_moe_prefill_plan", &tiered_moe::tiered_moe_prefill_plan);
    m.def("tiered_moe_prefill_wave_prepare", &tiered_moe::tiered_moe_prefill_wave_prepare);
    m.def("tiered_moe_prefill_prefetch_tile", &tiered_moe::tiered_moe_prefill_prefetch_tile);
}
