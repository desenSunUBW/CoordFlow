"""EPLB for OLMoE in vLLM (every COORDFLOW_VLLM_MODE run, every arm alike). vLLM's OlmoeForCausalLM does not
implement the MixtureOfExperts interface, so --enable-eplb fails its start-up assert (gpu_model_runner
eplb_step: self._moe_model is None). This adds the four pieces Qwen3-MoE has
(vllm/model_executor/models/qwen3_moe.py), applied to vllm/model_executor/models/olmoe.py on import:

- the MoE block builds its FusedMoE with enable_eplb and the redundant experts, and records the
  logical / physical / local expert counts;
- the expert weight mapping lists the physical experts (num_redundant_experts);
- the loader asks each mapping whether the weight landed (return_success), since a checkpoint expert
  may belong to another rank's replica, and never renames inside the mapping loop;
- the model exposes the MoE metadata (moe_layers, expert counts, set_eplb_state from the interface,
  update_physical_experts_metadata).

With 0 redundant experts and EPLB off, the model builds and loads exactly as before.
"""
import functools
import typing

from torch import nn


def install(module):
    from vllm.config import get_current_vllm_config
    from vllm.distributed import get_ep_group
    from vllm.model_executor.layers.fused_moe import FusedMoE
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.models.interfaces import MixtureOfExperts
    from vllm.model_executor.models.utils import PPMissingLayer
    from vllm.model_executor.layers.fused_moe import fused_moe_make_expert_params_mapping
    OlmoeMoE, OlmoeModel, Causal = module.OlmoeMoE, module.OlmoeModel, module.OlmoeForCausalLM

    def moe_init(self, num_experts, top_k, hidden_size, intermediate_size, params_dtype=None,
                 quant_config=None, tp_size=None, prefix=""):
        nn.Module.__init__(self)
        pc = get_current_vllm_config().parallel_config
        self.hidden_size = hidden_size
        self.enable_eplb = pc.enable_eplb
        self.n_routed_experts = self.n_logical_experts = num_experts
        self.n_redundant_experts = pc.eplb_config.num_redundant_experts
        self.n_physical_experts = num_experts + self.n_redundant_experts
        self.n_local_physical_experts = self.n_physical_experts // get_ep_group().device_group.size()
        self.gate = ReplicatedLinear(hidden_size, num_experts, bias=False, quant_config=None,
                                     prefix=f"{prefix}.gate")
        self.experts = FusedMoE(num_experts=num_experts, top_k=top_k, hidden_size=hidden_size,
                                intermediate_size=intermediate_size, renormalize=False,
                                quant_config=quant_config, tp_size=tp_size, prefix=f"{prefix}.experts",
                                enable_eplb=self.enable_eplb, num_redundant_experts=self.n_redundant_experts)
    OlmoeMoE.__init__ = moe_init

    model_init = OlmoeModel.__init__

    @functools.wraps(model_init)        # vLLM inspects the signature for vllm_config
    def model_init_eplb(self, *a, vllm_config, **kw):
        model_init(self, *a, vllm_config=vllm_config, **kw)
        self.num_redundant_experts = vllm_config.parallel_config.eplb_config.num_redundant_experts
    OlmoeModel.__init__ = model_init_eplb

    def get_expert_mapping(self):
        return fused_moe_make_expert_params_mapping(
            self, ckpt_gate_proj_name="gate_proj", ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj", num_experts=self.config.num_experts,
            num_redundant_experts=self.num_redundant_experts)
    OlmoeModel.get_expert_mapping = get_expert_mapping

    is_pp_missing = module.is_pp_missing_parameter
    default_loader = module.default_weight_loader
    logger = module.logger

    def load_weights(self, weights):
        """vLLM's OlmoeModel.load_weights with Qwen3-MoE's expert loop."""
        stacked = [("qkv_proj", "q_proj", "q"), ("qkv_proj", "k_proj", "k"), ("qkv_proj", "v_proj", "v")]
        params = dict(self.named_parameters())
        loaded = set()
        expert_mapping = self.get_expert_mapping()
        for name, w in weights:
            for param_name, weight_name, shard_id in stacked:
                if weight_name not in name or "mlp.experts" in name:
                    continue
                name = name.replace(weight_name, param_name)
                if name.endswith(".bias") and name not in params:
                    continue
                if is_pp_missing(name, self) or name not in params:
                    continue
                p = params[name]
                p.weight_loader(p, w, shard_id)
                break
            else:
                is_expert = False
                for param_name, weight_name, expert_id, shard_id in expert_mapping:
                    if weight_name not in name:
                        continue
                    is_expert = True                 # an expert weight, here or on another rank
                    mapped = name.replace(weight_name, param_name)
                    if is_pp_missing(mapped, self):
                        continue
                    p = params[mapped]
                    ok = typing.cast(typing.Callable[..., bool], p.weight_loader)(
                        p, w, mapped, shard_id=shard_id, expert_id=expert_id, return_success=True)
                    if ok:
                        name = mapped
                        break
                else:
                    if is_expert:                    # not mapped to this rank
                        continue
                    if name.endswith(".bias") and name not in params:
                        continue
                    if is_pp_missing(name, self):
                        continue
                    if name.endswith("kv_scale"):
                        remapped = name.replace(".kv_scale", ".attn.kv_scale")
                        if remapped not in params:
                            logger.warning_once("Found kv scale %s in the checkpoint but no %s in the "
                                                "model; kv-scale is not loaded.", name, remapped)
                            continue
                        name = remapped
                    p = params[name]
                    getattr(p, "weight_loader", default_loader)(p, w)
            loaded.add(name)
        return loaded
    OlmoeModel.load_weights = load_weights

    causal_init = Causal.__init__

    @functools.wraps(causal_init)
    def causal_init_eplb(self, *a, **kw):
        causal_init(self, *a, **kw)
        self.expert_weights = []
        self.moe_layers = []
        example = None
        for layer in self.model.layers:
            if isinstance(layer, PPMissingLayer):
                continue
            if isinstance(layer.mlp, OlmoeMoE):
                example = layer.mlp
                self.moe_layers.append(layer.mlp.experts)
        self.num_moe_layers = len(self.moe_layers)
        self.num_expert_groups = 1
        self.num_shared_experts = 0
        self.num_logical_experts = example.n_logical_experts
        self.num_physical_experts = example.n_physical_experts
        self.num_local_physical_experts = example.n_local_physical_experts
        self.num_routed_experts = example.n_routed_experts
        self.num_redundant_experts = example.n_redundant_experts
    Causal.__init__ = causal_init_eplb

    def update_physical_experts_metadata(self, num_physical_experts, num_local_physical_experts):
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for layer in self.model.layers:
            if isinstance(layer, PPMissingLayer):
                continue
            if isinstance(layer.mlp, OlmoeMoE):
                moe = layer.mlp
                moe.n_local_physical_experts = num_local_physical_experts
                moe.n_physical_experts = num_physical_experts
                moe.n_redundant_experts = self.num_redundant_experts
                moe.experts.update_expert_map()
    Causal.set_eplb_state = MixtureOfExperts.set_eplb_state
    Causal.update_physical_experts_metadata = update_physical_experts_metadata
    print("[coordflow-vllm] OLMoE: EPLB interface added (as Qwen3-MoE's)", flush=True)
