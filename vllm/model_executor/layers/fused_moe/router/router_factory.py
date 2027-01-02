# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable

import torch

import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed.eplb.eplb_state import EplbLayerState
from vllm.model_executor.layers.fused_moe.config import (
    RoutingMethodType,
    get_routing_method_type,
)
from vllm.model_executor.layers.fused_moe.router.accept_moe_router import (
    AcceptMoERouter,
)
from vllm.model_executor.layers.fused_moe.router.aiter_shared_routed_fused_moe_router import (  # noqa: E501
    AiterSharedRoutedFusedMoERouter,
)
from vllm.model_executor.layers.fused_moe.router.cpu_router import CPURouter
from vllm.model_executor.layers.fused_moe.router.custom_routing_router import (
    CustomRoutingRouter,
)
from vllm.model_executor.layers.fused_moe.router.expert_budget_router import (
    ExpertBudgetRouter,
)
from vllm.model_executor.layers.fused_moe.router.fused_moe_router import (
    FusedMoERouter,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
    FusedTopKBiasRouter,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
    FusedTopKRouter,
)
from vllm.model_executor.layers.fused_moe.router.gemma4_budget_router import (
    Gemma4BudgetRouter,
)
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
    GroupedTopKRouter,
)
from vllm.model_executor.layers.fused_moe.router.nemotron_budget_router import (
    NemotronBudgetRouter,
)
from vllm.model_executor.layers.fused_moe.router.routing_simulator_router import (
    RoutingSimulatorRouter,
)
from vllm.model_executor.layers.fused_moe.router.zero_expert_router import (
    ZeroExpertRouter,
)
from vllm.platforms import current_platform


def create_fused_moe_router(
    # common parameters
    top_k: int,
    global_num_experts: int,
    renormalize: bool = True,
    # grouped topk parameters
    use_grouped_topk: bool = False,
    num_expert_group: int | None = None,
    topk_group: int | None = None,
    scoring_func: str = "softmax",
    num_fused_shared_experts: int = 0,
    shared_expert_weight: float = 1.0,
    # grouped topk + fused topk bias parameters
    routed_scaling_factor: float = 1.0,
    e_score_correction_bias: torch.Tensor | None = None,
    # custom routing parameters
    custom_routing_function: Callable | None = None,
    # eplb parameters
    eplb_state: EplbLayerState | None = None,
    # zero expert parameters
    zero_expert_type: str | None = None,
    num_logical_experts: int | None = None,
    hash_indices_table: torch.Tensor | None = None,
    # Deepseek V4 vision routing bias parameters
    bias_vl: torch.Tensor | None = None,
    image_sentinel_lo: int = 0,
    skip_padding: bool = False,
    layer_index: int | None = None,
) -> FusedMoERouter:
    """Factory function to create the appropriate FusedMoERouter subclass based on
    the provided parameters.

    Expert budgeting supports softmax, Gemma 4 and Nemotron sigmoid routing.
    Otherwise, the selection logic follows this priority order:
    1. ZeroExpertRouter - if zero_expert_type is not None
    2. CPURouter - on CPU, before scheme-specific routers
    3. GroupedTopKRouter - if use_grouped_topk is True and the grouped routing
       cannot fall through while preserving routing and scaling semantics
    4. CustomRoutingRouter - if custom_routing_function is not None
    5. FusedTopKBiasRouter - if e_score_correction_bias or hash_indices_table
       is not None
    6. AiterSharedRoutedFusedMoERouter - if num_fused_shared_experts > 0,
       scoring_func is softmax, and AITER shared-expert fusion is enabled
    7. FusedTopKRouter - default fallback

    When VLLM_MOE_ROUTING_SIMULATION_STRATEGY is set, the selected router
    supplies the kernel routing method and is replaced by a
    RoutingSimulatorRouter.

    Common arguments:
        top_k: Number of experts to select per token
        global_num_experts: Total number of experts in the model
        renormalize: Whether to renormalize the routing weights
        routing_method_type: Optional explicit routing method type
        layer_index: Target decoder-layer index for per-layer expert budgets

    Grouped topk arguments:
        use_grouped_topk: Whether to use grouped top-k routing
        num_expert_group: Number of expert groups (for grouped routing)
        topk_group: Top-k within each group (for grouped routing)
        scoring_func: Scoring function to use ("softmax" or "sigmoid")
        num_fused_shared_experts: Number of fused shared experts (for ROCm AITER)
        skip_padding: Whether to invalidate routes for padding rows

    Grouped topk and fused topk bias arguments:
        routed_scaling_factor: Scaling factor for routed weights
        e_score_correction_bias: Optional bias correction for expert scores

    Custom routing arguments:
        custom_routing_function: Optional custom routing function

    EPLB arguments:
        eplb_state: Optional EplbLayerState, None when EPLB is disabled.

    Zero expert arguments:
        zero_expert_type: Type of zero expert (e.g. identity). If not None,
            creates a ZeroExpertRouter.
        num_logical_experts: Number of real (non-zero) experts. Required when
            zero_expert_type is not None.

    Hash Indices Table:
        Used to map input_ids to experts, need for Deepseek V4

    Returns:
        An instance of the appropriate FusedMoERouter subclass

    """
    vllm_config = get_current_vllm_config_or_none()
    speculative_config = (
        vllm_config.speculative_config if vllm_config is not None else None
    )
    expert_budget = (
        speculative_config.get_expert_budget(layer_index)
        if speculative_config is not None
        else None
    )
    if speculative_config is not None and speculative_config.has_expert_budget:
        if (
            expert_budget is not None
            and not top_k <= expert_budget <= global_num_experts
        ):
            raise ValueError(
                "expert_budget must be between the layer's top_k "
                f"({top_k}) and number of experts ({global_num_experts})"
            )
        nemotron = (
            scoring_func == "sigmoid"
            and e_score_correction_bias is not None
            and renormalize
            and (not use_grouped_topk or num_expert_group == topk_group == 1)
            and not speculative_config.has_reuse_gate
            and top_k == 22
            and global_num_experts == 512
        )
        softmax = (
            scoring_func == "softmax"
            and not use_grouped_topk
            and e_score_correction_bias is None
        )
        gemma_gate = None
        if custom_routing_function is not None:
            from vllm.model_executor.models.gemma4 import Gemma4Router

            gate = getattr(custom_routing_function, "__self__", None)
            if (
                isinstance(gate, Gemma4Router)
                and getattr(custom_routing_function, "__func__", None)
                is Gemma4Router.routing_function
                and softmax
                and renormalize
                and top_k == 8
                and global_num_experts == 128
                and not speculative_config.has_reuse_gate
            ):
                gemma_gate = gate
        if (
            not current_platform.is_cuda()
            or not (softmax or nemotron)
            or (custom_routing_function is not None and gemma_gate is None)
            or hash_indices_table is not None
            or zero_expert_type is not None
            or num_fused_shared_experts != 0
            or routed_scaling_factor != 1.0
            or eplb_state is not None
            or bias_vl is not None
            or envs.VLLM_MOE_ROUTING_SIMULATION_STRATEGY != ""
        ):
            raise ValueError(
                "expert_budget requires ordinary CUDA softmax routing, Gemma 4 "
                "top-8 or Nemotron single-group sigmoid routing without other "
                "custom routing, hash routing, "
                "fused shared experts, routed scaling, EPLB, or routing simulation"
            )
        if gemma_gate is not None:
            if speculative_config.accept_moe_commitment_probs is not None or (
                expert_budget is not None and expert_budget < global_num_experts
            ):
                assert speculative_config.num_speculative_tokens is not None
                return Gemma4BudgetRouter(
                    gemma_gate,
                    expert_budget,
                    speculative_config.num_speculative_tokens + 1,
                    speculative_config.accept_moe_use_expert_scale,
                )
            return CustomRoutingRouter(
                top_k, global_num_experts, gemma_gate.routing_function
            )
        if nemotron:
            assert e_score_correction_bias is not None
            if speculative_config.accept_moe_commitment_probs is not None or (
                expert_budget is not None and expert_budget < global_num_experts
            ):
                assert speculative_config.num_speculative_tokens is not None
                return NemotronBudgetRouter(
                    e_score_correction_bias,
                    expert_budget,
                    speculative_config.num_speculative_tokens + 1,
                )
        elif speculative_config.accept_moe_commitment_probs is not None:
            return AcceptMoERouter(top_k, global_num_experts, renormalize=renormalize)
        strength = (
            speculative_config.reuse_gate_strength
            if speculative_config.has_reuse_gate
            else None
        )
        if (
            expert_budget is not None
            and expert_budget < global_num_experts
            and strength != 0
        ):
            return ExpertBudgetRouter(
                top_k=top_k,
                global_num_experts=global_num_experts,
                expert_budget=expert_budget,
                reuse_gate_strength=strength,
                renormalize=renormalize,
            )

    router: FusedMoERouter | None = None
    if zero_expert_type is not None:
        assert num_logical_experts is not None, (
            "num_logical_experts is required when zero_expert_type is set"
        )
        assert e_score_correction_bias is not None, (
            "e_score_correction_bias is required when zero_expert_type is set"
        )
        router = ZeroExpertRouter(
            top_k=top_k,
            global_num_experts=global_num_experts,
            eplb_state=eplb_state,
            e_score_correction_bias=e_score_correction_bias,
            num_logical_experts=num_logical_experts,
            zero_expert_type=zero_expert_type,
            scoring_func=scoring_func,
            renormalize=renormalize,
            routed_scaling_factor=routed_scaling_factor,
        )

    elif current_platform.is_cpu():
        # CPURouter covers every routing scheme CPU MoE experts support
        # (plain softmax, grouped topk, custom routing functions, and
        # DeepSeek V4's sqrtsoftplus/hash routing) in a single class, so it
        # takes priority over the scheme-specific routers below.
        router = CPURouter(
            top_k=top_k,
            global_num_experts=global_num_experts,
            use_grouped_topk=use_grouped_topk,
            num_expert_group=num_expert_group,
            topk_group=topk_group,
            renormalize=renormalize,
            scoring_func=scoring_func,
            routed_scaling_factor=routed_scaling_factor,
            e_score_correction_bias=e_score_correction_bias,
            custom_routing_function=custom_routing_function,
            hash_indices_table=hash_indices_table,
            eplb_state=eplb_state,
        )

    elif use_grouped_topk:
        assert custom_routing_function is None
        if num_expert_group is None or topk_group is None:
            raise ValueError(
                "num_expert_group and topk_group must be provided when "
                "use_grouped_topk is True"
            )

        # For topk_group <= 1, grouped implementation is pure overhead.
        degenerate_grouping = num_expert_group <= 1 and topk_group <= 1
        # FusedTopKRouter cannot apply routed_scaling_factor, FusedTopKBiasRouter can.
        scaling_handled_downstream = (
            routed_scaling_factor == 1.0 or e_score_correction_bias is not None
        )

        # Degenerating must not change the advertised routing method, which drives
        # kernel selection. num_expert_group only affects it for biased routing.
        def advertised_routing_method(groups: int | None) -> RoutingMethodType:
            return get_routing_method_type(
                scoring_func=scoring_func,
                top_k=top_k,
                renormalize=renormalize,
                num_expert_group=groups,
                has_e_score_bias=e_score_correction_bias is not None,
            )

        routing_method_preserved = advertised_routing_method(
            num_expert_group
        ) == advertised_routing_method(None)

        if not (
            degenerate_grouping
            and scaling_handled_downstream
            and routing_method_preserved
        ):
            router = GroupedTopKRouter(
                top_k=top_k,
                global_num_experts=global_num_experts,
                eplb_state=eplb_state,
                num_expert_group=num_expert_group,
                topk_group=topk_group,
                renormalize=renormalize,
                scoring_func=scoring_func,
                routed_scaling_factor=routed_scaling_factor,
                e_score_correction_bias=e_score_correction_bias,
                num_fused_shared_experts=num_fused_shared_experts,
                skip_padding=skip_padding,
            )
        # Otherwise fall through to the non-grouped chain below.

    if router is None:
        if custom_routing_function is None:
            assert scoring_func in ["sigmoid", "softmax", "sqrtsoftplus"]

        if custom_routing_function is not None:
            router = CustomRoutingRouter(
                top_k=top_k,
                global_num_experts=global_num_experts,
                eplb_state=eplb_state,
                custom_routing_function=custom_routing_function,
                renormalize=renormalize,
            )

        elif e_score_correction_bias is not None or hash_indices_table is not None:
            router = FusedTopKBiasRouter(
                top_k=top_k,
                global_num_experts=global_num_experts,
                eplb_state=eplb_state,
                e_score_correction_bias=e_score_correction_bias,
                renormalize=renormalize,
                routed_scaling_factor=routed_scaling_factor,
                scoring_func=scoring_func,
                hash_indices_table=hash_indices_table,
                num_fused_shared_experts=num_fused_shared_experts,
                shared_expert_weight=shared_expert_weight,
                bias_vl=bias_vl,
                image_sentinel_lo=image_sentinel_lo,
            )

        elif (
            num_fused_shared_experts > 0
            and scoring_func == "softmax"
            and rocm_aiter_ops.is_fusion_moe_shared_experts_enabled()
        ):
            router = AiterSharedRoutedFusedMoERouter(
                top_k=top_k,
                global_num_experts=global_num_experts,
                eplb_state=eplb_state,
                num_fused_shared_experts=num_fused_shared_experts,
                renormalize=renormalize,
                scoring_func=scoring_func,
            )

        else:
            router = FusedTopKRouter(
                top_k=top_k,
                global_num_experts=global_num_experts,
                eplb_state=eplb_state,
                renormalize=renormalize,
                scoring_func=scoring_func,
            )

    if envs.VLLM_MOE_ROUTING_SIMULATION_STRATEGY != "":
        router = RoutingSimulatorRouter(
            top_k=top_k,
            global_num_experts=global_num_experts,
            kernel_routing_method_type=router.routing_method_type,
            eplb_state=eplb_state,
        )
    return router
